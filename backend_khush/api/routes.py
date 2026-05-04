"""
PowerMind — API Routes
FastAPI endpoint definitions with per-user scoping via JWT auth.
"""

from __future__ import annotations

import logging
import os
import shutil
from dataclasses import asdict
from typing import List, Optional
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile, File, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from api.schemas import (
    QueryRequest, QueryResponse, CitationResponse, EvidenceSnippet,
    IngestRequest, IngestResponse,
    SessionResponse, SessionSummary, SessionListResponse,
    HealthResponse,
)
from pipeline.rag_pipeline import RAGPipeline
from database import get_db
from database.models import User, Document, ChatSession, ChatTurn, session_documents
from auth.dependencies import get_current_user

logger = logging.getLogger(__name__)

router = APIRouter()

# Shared pipeline dictionary (user_id -> RAGPipeline)
_pipelines = {}

def get_pipeline(session_id: str) -> RAGPipeline:
    """Get or create a RAG pipeline scoped to a specific chat session."""
    if session_id not in _pipelines:
        from config.settings import get_settings
        settings = get_settings()
        pipeline = RAGPipeline(debug=settings.api.debug)
        # Each session gets its own isolated index directory
        pipeline._index_dir = Path(settings.storage.index_dir) / str(session_id)
        pipeline._chunks_dir = Path(settings.storage.chunks_dir) / str(session_id)
        pipeline.load_indexes(session_id=session_id)  # load chunks from SQLite
        _pipelines[session_id] = pipeline
    return _pipelines[session_id]

def clear_pipeline(session_id: str) -> None:
    """Remove a session's pipeline from cache and wipe its indexes."""
    pipeline = _pipelines.pop(session_id, None)
    if pipeline:
        pipeline.clear()


UPLOADS_DIR = Path("uploads")

def _user_upload_dir(user_id: str) -> Path:
    """Get or create the upload directory for a user."""
    d = UPLOADS_DIR / user_id
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# Request Models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str
    model: Optional[str] = None
    session_id: Optional[str] = None


# ---------------------------------------------------------------------------
# Upload & Document Endpoints (Authenticated)
# ---------------------------------------------------------------------------

@router.post("/upload", tags=["Documents"])
async def upload_documents(
    files: List[UploadFile] = File(...),
    session_id: Optional[str] = None,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Upload PDFs. Stores in per-user directory, ingests ONLY the new files into session's index."""
    try:
        user_dir = _user_upload_dir(user.id)
        saved_paths = []
        doc_records = []

        for file in files:
            file_path = user_dir / file.filename
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            saved_paths.append(str(file_path))

            # Check if doc already exists for this user
            existing = db.query(Document).filter(
                Document.user_id == user.id,
                Document.filename == file.filename,
            ).first()

            if existing:
                existing.file_size = file_path.stat().st_size
                doc_records.append(existing)
            else:
                doc = Document(
                    user_id=user.id,
                    filename=file.filename,
                    file_path=str(file_path),
                    file_size=file_path.stat().st_size,
                )
                db.add(doc)
                doc_records.append(doc)

        db.commit()

        # Ingest ONLY the newly uploaded files into the session-scoped pipeline
        if session_id:
            pipeline = get_pipeline(session_id)
            result = pipeline.ingest(saved_paths, force=True, session_id=session_id)
        else:
            pipeline = get_pipeline(f"{user.id}_pending")
            result = pipeline.ingest(saved_paths, force=True)  # no session yet, pickle fallback

        # Update page counts
        for doc in doc_records:
            doc.page_count = result.get("total_pages", 0) // max(len(doc_records), 1)
            db.add(doc)
        db.commit()

        # Save last file as uploaded.pdf for PDF viewer
        static_dir = Path("frontend")
        static_dir.mkdir(exist_ok=True)
        if saved_paths:
            shutil.copyfile(saved_paths[-1], static_dir / "uploaded.pdf")

        return {
            "message": f"Upload successful! {len(saved_paths)} file(s) ingested.",
            "filenames": [f.filename for f in files],
            "documents": [{"id": d.id, "filename": d.filename} for d in doc_records],
            "pages": result.get("total_pages", 0),
        }
    except Exception as e:
        logger.error("Upload failed: %s", e, exc_info=True)
        raise HTTPException(500, str(e))


@router.get("/documents", tags=["Documents"])
async def list_documents(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List all documents for the current user."""
    docs = db.query(Document).filter(Document.user_id == user.id).order_by(Document.uploaded_at.desc()).all()
    return {
        "documents": [
            {
                "id": d.id,
                "filename": d.filename,
                "page_count": d.page_count,
                "file_size": d.file_size,
                "uploaded_at": d.uploaded_at.isoformat() if d.uploaded_at else None,
                "expires_at": d.expires_at.isoformat() if d.expires_at else None,
            }
            for d in docs
        ]
    }


@router.delete("/documents/{doc_id}", tags=["Documents"])
async def delete_document(
    doc_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Delete a specific document owned by the current user."""
    doc = db.query(Document).filter(Document.id == doc_id, Document.user_id == user.id).first()
    if not doc:
        raise HTTPException(404, "Document not found")

    # Remove file from disk
    if os.path.exists(doc.file_path):
        os.remove(doc.file_path)

    db.delete(doc)
    db.commit()

    # Re-index remaining docs for this user
    remaining = db.query(Document).filter(Document.user_id == user.id).all()
    pipeline = get_pipeline(user.id)
    if remaining:
        pipeline.ingest([d.file_path for d in remaining], force=True)
    else:
        pipeline.clear()

    return {"message": f"Deleted {doc.filename}", "remaining": len(remaining)}


@router.delete("/upload/{filename}", tags=["Documents"])
async def delete_uploaded_doc_by_name(
    filename: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Delete a document by filename (backwards-compatible endpoint)."""
    doc = db.query(Document).filter(Document.user_id == user.id, Document.filename == filename).first()
    if not doc:
        raise HTTPException(404, f"File not found: {filename}")

    if os.path.exists(doc.file_path):
        os.remove(doc.file_path)

    db.delete(doc)
    db.commit()
    return {"message": f"Deleted {filename}"}


# ---------------------------------------------------------------------------
# Chat Endpoints (Authenticated)
# ---------------------------------------------------------------------------

@router.post("/chat", tags=["Chat"])
async def chat(
    request: ChatRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Chat endpoint — creates/reuses a DB-backed session for the user."""
    try:
        pipeline = get_pipeline(user.id)

        # Resolve or create session
        db_session = None
        if request.session_id:
            db_session = db.query(ChatSession).filter(
                ChatSession.id == request.session_id,
                ChatSession.user_id == user.id,
            ).first()

        if not db_session:
            db_session = ChatSession(user_id=user.id, title=request.message[:80])
            db.add(db_session)
            db.commit()
            db.refresh(db_session)

        # Run the RAG pipeline
        answer = pipeline.query(request.message, session_id=db_session.id, model=request.model)

        # Save turn to DB
        turn = ChatTurn(
            session_id=db_session.id,
            query=request.message,
            response=answer.answer,
            confidence=answer.confidence_level.value,
            score=answer.confidence_score,
        )
        db.add(turn)

        # Update session title from first message
        if len(db.query(ChatTurn).filter(ChatTurn.session_id == db_session.id).all()) <= 1:
            db_session.title = request.message[:80]

        db.commit()

        # Build response
        points = [
            {"text": c.text_snippet[:150] + "..." if c.text_snippet else "", "page": c.page}
            for c in answer.citations
        ]
        evidence_list = []
        for e in answer.evidence_snippets:
            if isinstance(e, dict):
                evidence_list.append({"text": e.get("text", ""), "page": e.get("page", 0), "score": e.get("score", 0)})
            else:
                evidence_list.append({"text": getattr(e, "text", ""), "page": getattr(e, "page", 0), "score": getattr(e, "score", 0)})

        return {
            "summary": answer.answer,
            "points": points,
            "evidence": evidence_list,
            "session_id": db_session.id,
        }
    except Exception as e:
        logger.error("Chat failed: %s", e, exc_info=True)
        raise HTTPException(500, str(e))


@router.post("/chat/stream", tags=["Chat"])
async def chat_stream(
    request: ChatRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Streaming chat endpoint using Server-Sent Events."""
    import json as _json
    from fastapi.responses import StreamingResponse

    # Resolve or create session
    db_session = None
    if request.session_id:
        db_session = db.query(ChatSession).filter(
            ChatSession.id == request.session_id,
            ChatSession.user_id == user.id,
        ).first()

    if not db_session:
        db_session = ChatSession(user_id=user.id, title=request.message[:80])
        db.add(db_session)
        db.commit()
        db.refresh(db_session)

    session_id = db_session.id

    def event_generator():
        try:
            # Migrate pending pipeline (docs uploaded before session existed)
            pending_key = f"{user.id}_pending"
            if pending_key in _pipelines and session_id not in _pipelines:
                old_pipeline = _pipelines.pop(pending_key)
                _pipelines[session_id] = old_pipeline
                
                # Update the index/chunk dirs to session-scoped paths
                from config.settings import get_settings
                settings = get_settings()
                old_index_dir = Path(settings.storage.index_dir) / pending_key
                old_chunks_dir = Path(settings.storage.chunks_dir) / pending_key
                new_index_dir = Path(settings.storage.index_dir) / str(session_id)
                new_chunks_dir = Path(settings.storage.chunks_dir) / str(session_id)
                
                # Physically move the files if they exist
                import shutil
                if old_index_dir.exists() and not new_index_dir.exists():
                    shutil.move(str(old_index_dir), str(new_index_dir))
                    logger.info("Migrated index dir: %s -> %s", old_index_dir, new_index_dir)
                else:
                    new_index_dir.mkdir(parents=True, exist_ok=True)

                if old_chunks_dir.exists() and not new_chunks_dir.exists():
                    shutil.move(str(old_chunks_dir), str(new_chunks_dir))
                    logger.info("Migrated chunks dir: %s -> %s", old_chunks_dir, new_chunks_dir)
                else:
                    new_chunks_dir.mkdir(parents=True, exist_ok=True)
                
                # Update the pipeline object
                old_pipeline._index_dir = new_index_dir
                old_pipeline._chunks_dir = new_chunks_dir

            pipeline = get_pipeline(session_id)

            # Send session ID first
            yield f"event: session\ndata: {_json.dumps({'session_id': session_id})}\n\n"

            for event_type, data in pipeline.query_stream(
                request.message,
                session_id=session_id,
                model=request.model,
            ):
                yield f"event: {event_type}\ndata: {_json.dumps(data)}\n\n"

                # Save turn to DB when stream completes
                if event_type == "done":
                    try:
                        from database import SessionLocal
                        save_db = SessionLocal()
                        turn = ChatTurn(
                            session_id=session_id,
                            query=request.message,
                            response=data.get("full_answer", ""),
                            confidence=data.get("confidence", "MEDIUM"),
                            score=data.get("score", 0.0),
                        )
                        save_db.add(turn)
                        save_db.commit()
                        save_db.close()
                    except Exception as save_err:
                        logger.warning("Failed to save stream turn: %s", save_err)

        except Exception as e:
            logger.error("Stream chat failed: %s", e, exc_info=True)
            yield f"event: error\ndata: {_json.dumps({'message': str(e)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Session Management (Authenticated)
# ---------------------------------------------------------------------------

@router.get("/sessions", tags=["Sessions"])
async def list_sessions(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List all chat sessions for the current user."""
    sessions = db.query(ChatSession).filter(
        ChatSession.user_id == user.id
    ).order_by(ChatSession.updated_at.desc()).all()

    return {
        "sessions": [
            {
                "session_id": s.id,
                "title": s.title,
                "message_count": len(s.turns),
                "created_at": s.created_at.isoformat() if s.created_at else None,
                "updated_at": s.updated_at.isoformat() if s.updated_at else None,
            }
            for s in sessions
        ]
    }


@router.get("/sessions/{session_id}", tags=["Sessions"])
async def get_session(
    session_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Retrieve conversation history for a session owned by the current user."""
    session = db.query(ChatSession).filter(
        ChatSession.id == session_id,
        ChatSession.user_id == user.id,
    ).first()

    if not session:
        raise HTTPException(404, f"Session not found: {session_id}")

    return {
        "session_id": session.id,
        "title": session.title,
        "turns": [
            {
                "query": t.query,
                "response": t.response,
                "confidence": t.confidence,
                "score": t.score,
                "created_at": t.created_at.isoformat() if t.created_at else None,
            }
            for t in session.turns
        ],
        "created_at": session.created_at.isoformat() if session.created_at else None,
        "updated_at": session.updated_at.isoformat() if session.updated_at else None,
    }


@router.delete("/sessions/{session_id}", tags=["Sessions"])
async def delete_session(
    session_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Delete a chat session and wipe its isolated document index."""
    session = db.query(ChatSession).filter(
        ChatSession.id == session_id,
        ChatSession.user_id == user.id,
    ).first()

    if not session:
        raise HTTPException(404, f"Session not found: {session_id}")

    db.delete(session)
    db.commit()

    # Wipe the session-scoped vector index so old docs don't linger
    clear_pipeline(session_id)

    return {"message": "Session deleted", "session_id": session_id}


@router.post("/clear", tags=["Documents"])
async def clear_index(
    user: User = Depends(get_current_user),
):
    """Clear the current pipeline index."""
    try:
        pipeline = get_pipeline(user.id)
        pipeline.clear()
        static_pdf = Path("frontend") / "uploaded.pdf"
        if static_pdf.exists():
            static_pdf.unlink()
        return {"message": "Index cleared."}
    except Exception as e:
        logger.error("Clear failed: %s", e, exc_info=True)
        raise HTTPException(500, str(e))


# ---------------------------------------------------------------------------
# Public Endpoints (No Auth)
# ---------------------------------------------------------------------------

@router.get("/models", tags=["System"])
async def list_models():
    """Available LLM models."""
    return {
        "cloud": [
            {"id": "llama-3.1-8b-instant", "name": "Llama 3.1 8B", "provider": "groq", "icon": "🦙"},
            {"id": "gemma2-9b-it", "name": "Gemma 2 9B", "provider": "groq", "icon": "✨"},
            {"id": "llama-3.3-70b-versatile", "name": "Llama 3.3 70B", "provider": "groq", "icon": "🦙"},
            {"id": "gemini-2.5-flash", "name": "Gemini 2.5 Flash", "provider": "google", "icon": "🚀"},
        ],
        "local": []
    }


@router.get("/pdf-page", tags=["Documents"])
async def get_pdf_page(page: int = 1, highlight: str = ""):
    """Render a PDF page as a highlighted PNG image."""
    import fitz
    from fastapi.responses import Response

    pdf_path = os.path.join("frontend", "uploaded.pdf")
    if not os.path.exists(pdf_path):
        raise HTTPException(404, "No PDF uploaded yet.")

    try:
        doc = fitz.open(pdf_path)
        if page < 1 or page > len(doc):
            doc.close()
            raise HTTPException(400, f"Page {page} out of range (1-{len(doc)})")

        pg = doc[page - 1]

        if highlight and highlight.strip():
            import re as _re
            # Split the evidence text into individual sentences for surgical highlighting
            raw = highlight.strip()
            sentences = _re.split(r'(?<=[.!?])\s+', raw)
            # Also try the full text and 4-gram windows as fallback
            search_terms = [raw] + sentences
            if len(raw.split()) > 4:
                words = raw.split()
                for i in range(len(words) - 3):
                    search_terms.append(" ".join(words[i:i+4]))

            found_any = False
            for term in search_terms:
                term = term.strip()
                if len(term) < 8:
                    continue
                rects = pg.search_for(term, quads=False)
                for rect in rects:
                    found_any = True
                    annot = pg.add_highlight_annot(rect)
                    annot.set_colors(stroke=(1, 0.85, 0.0))   # vivid yellow
                    annot.set_opacity(0.6)
                    annot.update()


        try:
            for img_info in pg.get_image_info(xrefs=True):
                bbox = img_info.get("bbox")
                if bbox:
                    rect = fitz.Rect(bbox)
                    if rect.width > 50 and rect.height > 50:
                        shape = pg.new_shape()
                        shape.draw_rect(rect)
                        # Solid red border with semi-transparent yellow fill
                        shape.finish(color=(1.0, 0, 0), width=4, fill=(1, 0.9, 0.2), fill_opacity=0.2)
                        shape.commit()
        except Exception:
            pass

        try:
            drawings = pg.get_drawings()
            if drawings:
                all_rects = [fitz.Rect(d["rect"]) for d in drawings if d.get("rect")]
                if all_rects:
                    merged = []
                    for r in sorted(all_rects, key=lambda x: (x.y0, x.x0)):
                        if r.width < 50 or r.height < 50:
                            continue
                        placed = False
                        for i, m in enumerate(merged):
                            if abs(m.y0 - r.y0) < 20 or m.intersects(r):
                                merged[i] = m | r
                                placed = True
                                break
                        if not placed:
                            merged.append(r)
                    if merged:
                        shape = pg.new_shape()
                        for r in merged:
                            if r.width > 50 and r.height > 50:
                                shape.draw_rect(r)
                        shape.finish(color=(1.0, 0, 0), width=4, fill=(1, 0.9, 0.2), fill_opacity=0.2)
                        shape.commit()
        except Exception:
            pass

        # Finalize and return as PDF bytes
        pdf_bytes = doc.write()
        doc.close()
        
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": "inline",
                "Access-Control-Allow-Origin": "*",
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("PDF page render failed: %s", e, exc_info=True)
        raise HTTPException(500, str(e))


@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """System health check."""
    # Check if at least one user index exists, or just return ok
    indexed = any(p._is_indexed for p in _pipelines.values())
    return HealthResponse(status="ok", indexed=indexed, version="2.0.0")
