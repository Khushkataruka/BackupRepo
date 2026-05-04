"""
PowerMind — RAG Pipeline Orchestrator
End-to-end pipeline connecting ingestion → retrieval → reranking → confidence → LLM → formatting.
"""

from __future__ import annotations

import logging
import pickle
import time
from pathlib import Path
from typing import Dict, List, Optional

class StepTimer:
    def __init__(self, step_name: str, log_file: str = "pipeline_timing.log"):
        self.step_name = step_name
        self.log_file = log_file

    def __enter__(self):
        self.start_time = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = time.time() - self.start_time
        logger.info("Step '%s' took %.4f seconds", self.step_name, elapsed)
        try:
            with open(self.log_file, "a") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} - {self.step_name} - {elapsed:.4f}s\n")
        except Exception as e:
            logger.warning("Failed to write to timing log: %s", e)

from config.settings import get_settings, setup_logging
from ingestion.pdf_processor import PDFProcessor, ProcessedDocument
import os

from chunking.smart_chunker import SmartChunker, ChunkStore
from embedding.embedder import Embedder
from retrieval.faiss_index import FAISSIndex
from retrieval.bm25_index import BM25Index
from retrieval.hybrid import HybridRetriever
from retrieval.parent_retriever import ParentRetriever, ParentContext
from reranking.reranker import Reranker
from confidence.scorer import ConfidenceScorer, ConfidenceLevel, RawScores, ConfidenceResult
from llm.groq_client import GroqClient
from llm.query_rewriter import QueryRewriter
from llm.grounding_guard import GroundingGuard
from llm.answer_formatter import AnswerFormatter, FormattedAnswer
from memory.conversation import ConversationMemory
from memory.entity_tracker import EntityTracker

logger = logging.getLogger(__name__)


class RAGPipeline:
    """End-to-end RAG pipeline with hybrid search and 3-level confidence."""

    def __init__(self, debug: bool = False) -> None:
        setup_logging()
        self.settings = get_settings()
        self.debug = debug

        # Core components (lazy-initialized on first use)
        self._pdf_processor = PDFProcessor()
            
        self._chunker = SmartChunker()
        self._embedder: Optional[Embedder] = None
        self._faiss: Optional[FAISSIndex] = None
        self._bm25: Optional[BM25Index] = None
        self._hybrid: Optional[HybridRetriever] = None
        self._parent_retriever: Optional[ParentRetriever] = None
        self._reranker: Optional[Reranker] = None
        self._confidence = ConfidenceScorer()
        self._groq: Optional[GroqClient] = None
        self._query_rewriter: Optional[QueryRewriter] = None
        self._grounding_guard = GroundingGuard()
        self._formatter = AnswerFormatter()
        self._memory = ConversationMemory()
        self._entity_trackers: Dict[str, EntityTracker] = {}

        # State
        self._chunk_store: Optional[ChunkStore] = None
        self._is_indexed = False

        # Storage paths
        self._index_dir = Path(self.settings.storage.index_dir)
        self._chunks_dir = Path(self.settings.storage.chunks_dir)

        # Attempt to load indexes on startup
        self.load_indexes()

    # ------------------------------------------------------------------
    # Lazy initialization
    # ------------------------------------------------------------------

    def _get_embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder()
        return self._embedder

    def _get_groq(self) -> GroqClient:
        if self._groq is None:
            self._groq = GroqClient()
        return self._groq

    def _get_gemini(self):
        if getattr(self, "_gemini", None) is None:
            from llm.gemini_client import GeminiClient
            self._gemini = GeminiClient()
        return self._gemini

    def _get_reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = Reranker()
        return self._reranker

    def _get_query_rewriter(self) -> QueryRewriter:
        if self._query_rewriter is None:
            self._query_rewriter = QueryRewriter(self._get_groq())
        return self._query_rewriter

    def _get_entity_tracker(self, session_id: str) -> EntityTracker:
        if session_id not in self._entity_trackers:
            self._entity_trackers[session_id] = EntityTracker()
        return self._entity_trackers[session_id]

    def _get_nli_verifier(self):
        if not hasattr(self, "_nli_verifier") or self._nli_verifier is None:
            from llm.nli_verifier import NLIVerifier
            self._nli_verifier = NLIVerifier()
        return self._nli_verifier

    # ------------------------------------------------------------------
    # Phase 1: Ingestion & Indexing
    # ------------------------------------------------------------------

    def ingest(self, paths: List[str], force: bool = False, session_id: str = None) -> Dict:
        """Ingest PDFs, chunk, embed, and build indexes."""
        logger.info("═" * 60)
        logger.info("INGESTION STARTED — %d paths", len(paths))
        logger.info("═" * 60)

        # 1. PDF Processing
        documents: List[ProcessedDocument] = []
        with StepTimer("PDF Processing"):
            for p in paths:
                path = Path(p)
                if path.is_dir():
                    documents.extend(self._pdf_processor.process_directory(path))
                elif path.is_file():
                    documents.append(self._pdf_processor.process_file(path))

        if not documents:
            raise ValueError("No documents found to ingest")

        total_pages = sum(d.total_pages for d in documents)
        logger.info("Processed %d documents, %d total pages", len(documents), total_pages)

        # 2. Smart Chunking
        with StepTimer("Smart Chunking"):
            self._chunk_store = self._chunker.chunk_documents(documents)
            num_children = len(self._chunk_store.child_chunks)
            num_parents = len(self._chunk_store.parent_chunks)
        logger.info("Chunked → %d children, %d parents", num_children, num_parents)

        if num_children == 0:
            raise ValueError(
                "No text could be extracted from the uploaded document. "
                "The PDF may be empty or contain only unsupported content."
            )

        # 3. Embedding (child chunks only — parents are for context expansion)
        embedder = self._get_embedder()
        texts = self._chunk_store.all_children_texts
        ids = self._chunk_store.all_children_ids
        with StepTimer("Passage Embedding"):
            embeddings = embedder.encode_passages(texts)

        # 4. Build FAISS index
        with StepTimer("FAISS Index Build"):
            self._faiss = FAISSIndex()
            metadata = [
                {"page": c.page_number, "doc_id": c.document_id, "section": c.section_heading}
                for c in self._chunk_store.child_chunks
            ]
            self._faiss.build(embeddings, ids, metadata)

        # 5. Build BM25 index
        with StepTimer("BM25 Index Build"):
            self._bm25 = BM25Index()
            self._bm25.build(texts, ids, metadata)

        # 6. Build hybrid retriever
        self._hybrid = HybridRetriever(self._faiss, self._bm25)

        # 7. Build parent retriever
        self._parent_retriever = ParentRetriever(self._chunk_store)

        # 8. Persist — pass session_id so chunks go to SQLite
        self._persist_indexes(session_id=session_id)
        self._is_indexed = True

        result = {
            "documents": len(documents),
            "total_pages": total_pages,
            "child_chunks": num_children,
            "parent_chunks": num_parents,
            "embedding_dim": embedder.dimension,
            "status": "success",
        }
        logger.info("INGESTION COMPLETE: %s", result)
        return result

    def _persist_indexes(self, session_id: str = None) -> None:
        """Save FAISS+BM25 to disk. Save chunk text to SQLite (replaces pickle)."""
        self._index_dir.mkdir(parents=True, exist_ok=True)

        if self._faiss:
            self._faiss.save(self._index_dir)
        if self._bm25:
            self._bm25.save(self._index_dir)

        # Persist chunk text to SQLite if we have a session_id
        if session_id and self._chunk_store:
            try:
                from database import SessionLocal
                from database.models import DocumentChunk
                db = SessionLocal()
                # Remove old chunks for this session first
                db.query(DocumentChunk).filter(DocumentChunk.session_id == session_id).delete()
                # Insert all chunks
                all_chunks = self._chunk_store.child_chunks + self._chunk_store.parent_chunks
                for c in all_chunks:
                    db.add(DocumentChunk(
                        chunk_id=c.chunk_id,
                        session_id=session_id,
                        chunk_type=c.chunk_type,
                        parent_id=c.parent_id,
                        document_id=c.document_id,
                        source_path=c.source_path,
                        page_number=c.page_number,
                        text=c.text,
                        token_count=c.token_count,
                        section_heading=c.section_heading,
                    ))
                db.commit()
                db.close()
                logger.info("Saved %d chunks to SQLite for session %s", len(all_chunks), session_id)
            except Exception as e:
                logger.warning("Failed to save chunks to SQLite: %s", e)
        else:
            # Fallback: save pickle if no session_id (backwards compat)
            if self._chunk_store:
                self._chunks_dir.mkdir(parents=True, exist_ok=True)
                with open(self._chunks_dir / "chunk_store.pkl", "wb") as f:
                    pickle.dump(self._chunk_store, f)

        logger.info("Indexes persisted to %s", self._index_dir)

    def clear(self) -> None:
        """Clear all indexes and memory."""
        self._chunk_store = None
        self._faiss = None
        self._bm25 = None
        self._hybrid = None
        self._parent_retriever = None
        self._is_indexed = False
        
        # Remove persisted files
        import shutil
        if self._index_dir.exists():
            shutil.rmtree(self._index_dir)
            self._index_dir.mkdir(parents=True, exist_ok=True)
            
        if self._chunks_dir.exists():
            shutil.rmtree(self._chunks_dir)
            self._chunks_dir.mkdir(parents=True, exist_ok=True)
            
        logger.info("Indexes cleared.")

    def load_indexes(self, session_id: str = None) -> bool:
        """Load FAISS+BM25 from disk. Load chunk text from SQLite (replaces pickle)."""
        try:
            self._faiss = FAISSIndex()
            self._faiss.load(self._index_dir)

            self._bm25 = BM25Index()
            self._bm25.load(self._index_dir)

            # Try loading chunks from SQLite first
            chunk_store_loaded = False
            if session_id:
                try:
                    from database import SessionLocal
                    from database.models import DocumentChunk
                    from chunking.smart_chunker import Chunk, ChunkStore
                    db = SessionLocal()
                    db_chunks = db.query(DocumentChunk).filter(
                        DocumentChunk.session_id == session_id
                    ).all()
                    db.close()

                    if db_chunks:
                        child_chunks, parent_chunks = [], []
                        child_to_parent, parent_to_children = {}, {}
                        for dc in db_chunks:
                            c = Chunk(
                                chunk_id=dc.chunk_id,
                                text=dc.text,
                                document_id=dc.document_id,
                                source_path=dc.source_path,
                                page_number=dc.page_number,
                                chunk_type=dc.chunk_type,
                                parent_id=dc.parent_id,
                                token_count=dc.token_count or 0,
                                section_heading=dc.section_heading,
                            )
                            if dc.chunk_type == "child":
                                child_chunks.append(c)
                                if dc.parent_id:
                                    child_to_parent[dc.chunk_id] = dc.parent_id
                                    parent_to_children.setdefault(dc.parent_id, []).append(dc.chunk_id)
                            else:
                                parent_chunks.append(c)

                        self._chunk_store = ChunkStore(
                            child_chunks=child_chunks,
                            parent_chunks=parent_chunks,
                            child_to_parent=child_to_parent,
                            parent_to_children=parent_to_children,
                        )
                        chunk_store_loaded = True
                        logger.info("Loaded %d chunks from SQLite for session %s", len(db_chunks), session_id)
                except Exception as e:
                    logger.warning("SQLite chunk load failed: %s — trying pickle", e)

            # Fallback to pickle if SQLite load failed
            if not chunk_store_loaded:
                pkl_path = self._chunks_dir / "chunk_store.pkl"
                if pkl_path.exists():
                    with open(pkl_path, "rb") as f:
                        self._chunk_store = pickle.load(f)
                else:
                    raise FileNotFoundError("No chunk store found in SQLite or disk")

            self._hybrid = HybridRetriever(self._faiss, self._bm25)
            self._parent_retriever = ParentRetriever(self._chunk_store)
            self._is_indexed = True

            logger.info("Indexes loaded from disk")
            return True
        except Exception as e:
            logger.warning("Failed to load indexes: %s", e)
            return False

    # ------------------------------------------------------------------
    # Phase 2 + 3 + 4: Query Pipeline
    # ------------------------------------------------------------------

    def query(
        self,
        question: str,
        session_id: Optional[str] = None,
        model: Optional[str] = None,
    ) -> FormattedAnswer:
        """Full RAG query pipeline."""
        if not self._is_indexed:
            if not self.load_indexes():
                raise RuntimeError("No indexes found. Run ingest() first.")

        # Session management
        if session_id is None:
            session_id = self._memory.create_session()

        logger.info("═" * 60)
        logger.info("QUERY: '%s'  (session=%s)", question, session_id)
        logger.info("═" * 60)

        # Track entities
        entity_tracker = self._get_entity_tracker(session_id)
        entity_tracker.track(question)

        # 1. Query Rewriting (with conversation history)
        history = self._memory.get_history(session_id)
        rewriter = self._get_query_rewriter()
        with StepTimer("Query Rewriting"):
            rewritten_query = rewriter.rewrite(question, history)

        # 2. Embed the query
        embedder = self._get_embedder()
        with StepTimer("Query Embedding"):
            query_embedding = embedder.encode_query(rewritten_query)

        # Detect summarization requests
        is_summary = any(w in question.lower() for w in ["summary", "summarize", "overview", "outline", "what is this document"])

        if is_summary:
            logger.info("Summary query detected. Bypassing standard retrieval.")
            parent_chunks = self._chunk_store.parent_chunks
            if len(parent_chunks) <= 6:
                selected_parents = parent_chunks
            else:
                selected_parents = [
                    parent_chunks[0],
                    parent_chunks[1],
                    parent_chunks[len(parent_chunks) // 2],
                    parent_chunks[-2],
                    parent_chunks[-1]
                ]
            
            parent_contexts = [
                ParentContext(parent_chunk=p, child_ids=["summary"], source_child_scores={"summary": 1.0})
                for p in selected_parents
            ]
            
            confidence = ConfidenceResult(
                score=1.0, level=ConfidenceLevel.HIGH, explanation="Summary request bypass"
            )
        else:
            # 3. Hybrid Retrieval (FAISS + BM25 → RRF)
            with StepTimer("Hybrid Retrieval"):
                if not self._hybrid:
                    raise ValueError("Search index is unavailable. Please re-upload your document.")
                hybrid_results = self._hybrid.search(query_embedding, rewritten_query)

            if not hybrid_results:
                logger.warning("No retrieval results")
                answer = self._formatter.format_low_confidence(0.0)
                self._memory.add_turn(session_id, question, answer.answer, "LOW", 0.0)
                return answer

            # Collect individual scores for confidence
            chunk_ids = [r.chunk_id for r in hybrid_results]
            dense_scores = [r.dense_score for r in hybrid_results if r.dense_score is not None]
            sparse_scores = [r.sparse_score for r in hybrid_results if r.sparse_score is not None]

            # 4. Get chunk texts for reranking
            chunk_texts = []
            for cid in chunk_ids:
                chunk = self._chunk_store.get_chunk_by_id(cid)
                chunk_texts.append(chunk.text if chunk else "")

            # 5. Reranking
            reranker = self._get_reranker()
            with StepTimer("Reranking"):
                rerank_results = reranker.rerank(rewritten_query, chunk_ids, chunk_texts)
                reranker_scores = [r.reranker_score for r in rerank_results]

            # 6. Confidence Scoring
            raw_scores = RawScores(
                dense_scores=dense_scores,
                sparse_scores=sparse_scores,
                reranker_scores=reranker_scores,
            )
            with StepTimer("Confidence Scoring"):
                confidence = self._confidence.score(raw_scores)

            # 7. Parent Context Expansion (on reranked top-k)
            reranked_ids = [r.chunk_id for r in rerank_results]
            child_score_map = {r.chunk_id: r.reranker_score for r in rerank_results}
            with StepTimer("Parent Context Expansion"):
                parent_contexts = self._parent_retriever.expand(reranked_ids, child_score_map)

        # Build context string
        context_parts = []
        evidence_snippets = []
        for pc in parent_contexts:
            p = pc.parent_chunk
            context_parts.append(
                f"[Page {p.page_number} | Doc: {p.document_id}]\n{p.text}"
            )
            evidence_snippets.append({
                "page": p.page_number,
                "document_id": p.document_id,
                "text": p.text[:300] + "..." if len(p.text) > 300 else p.text,
                "score": max(pc.source_child_scores.values()) if pc.source_child_scores else 1.0,
                "images": p.metadata.get("images", []),
            })

        context = "\n\n---\n\n".join(context_parts)

        # Debug info
        debug_info = None
        if self.debug:
            debug_info = {
                "rewritten_query": rewritten_query,
                "hybrid_results_count": len(hybrid_results),
                "reranked_count": len(rerank_results),
                "parent_contexts_count": len(parent_contexts),
                "confidence": {
                    "score": confidence.score,
                    "level": confidence.level.value,
                    "explanation": confidence.explanation,
                    "thresholds": confidence.thresholds,
                },
                "top_dense_scores": dense_scores[:5],
                "top_sparse_scores": sparse_scores[:5],
                "top_reranker_scores": reranker_scores[:5],
                "entities": entity_tracker.get_recent_entities(),
            }

        # 8. Generate response based on confidence level
        if "gemini" in model.lower():
            llm = self._get_gemini()
        else:
            llm = self._get_groq()

        # Dynamic max_tokens: scale output length based on context richness
        # Keep tokens modest — the prompt already instructs proportional length
        context_len = len(context.split())
        num_chunks = len(parent_contexts)
        unique_pages = len(set(p.parent_chunk.page_number for p in parent_contexts))

        if context_len > 1500:
            dynamic_max_tokens = 4000
        elif context_len > 800:
            dynamic_max_tokens = 3000
        else:
            dynamic_max_tokens = 2000

        logger.info("Dynamic max_tokens=%d (context_words=%d, chunks=%d, pages=%d)",
                     dynamic_max_tokens, context_len, num_chunks, unique_pages)

        history_str = "\n".join([f"User: {q}\nAI: {a}" for q, a in history]) if history else "No previous history."
        
        top_k_str = "**Top Retrieved Sources used for generation:**\n\n"
        for pc in parent_contexts:
            snippet = pc.parent_chunk.text.replace('\n', ' ')[:100]
            top_k_str += f"- **Page {pc.parent_chunk.page_number}** (Doc: {pc.parent_chunk.document_id}): {snippet}...\n"
        top_k_str += "\n---\n\n"
        
        with StepTimer("LLM Generation"):
            # Choose system prompt: financial auditor for numeric queries, general otherwise
            is_numeric_q = self._hybrid._is_numerical_query(rewritten_query) if self._hybrid else False
            system_prompt = (
                AnswerFormatter.FINANCIAL_AUDITOR_SYSTEM_PROMPT
                if is_numeric_q
                else AnswerFormatter.GENERAL_SYSTEM_PROMPT
            )
            if is_numeric_q:
                logger.info("Financial auditor system prompt activated for numeric query")

            try:
                if confidence.level == ConfidenceLevel.HIGH:
                    prompt = AnswerFormatter.HIGH_CONFIDENCE_PROMPT.format(
                        context=context, query=rewritten_query,
                        num_chunks=num_chunks, num_pages=unique_pages,
                        history=history_str
                    )
                    llm_answer = llm.generate(
                        system_prompt=system_prompt,
                        user_prompt=prompt,
                        model=model,
                        max_tokens=dynamic_max_tokens,
                    )
                    answer = self._formatter.format_high_confidence(
                        top_k_str + llm_answer, confidence.score, evidence_snippets, debug_info,
                    )

                elif confidence.level == ConfidenceLevel.MEDIUM:
                    prompt = AnswerFormatter.MEDIUM_CONFIDENCE_PROMPT.format(
                        context=context, query=rewritten_query, history=history_str
                    )
                    llm_response = llm.generate(
                        system_prompt=system_prompt,
                        user_prompt=prompt,
                        model=model,
                        max_tokens=dynamic_max_tokens,
                    )
                    answer = self._formatter.format_medium_confidence(
                        llm_response, confidence.score, evidence_snippets, debug_info,
                    )

                else:  # LOW
                    answer = self._formatter.format_low_confidence(
                        confidence.score, debug_info,
                    )
            except Exception as e:
                logger.error("LLM Generation failed: %s", e, exc_info=True)
                answer = self._formatter.format_low_confidence(0.0, debug_info)
                answer.answer = f"Error during generation: {str(e)}"

        # 9. Store in conversation memory
        self._memory.add_turn(
            session_id, question, answer.answer,
            answer.confidence_level.value, answer.confidence_score,
        )

        answer.session_id = session_id

        logger.info("Response: level=%s score=%.4f",
                     answer.confidence_level.value, answer.confidence_score)
        return answer

    def query_stream(
        self,
        question: str,
        session_id: Optional[str] = None,
        model: Optional[str] = None,
    ):
        """Streaming RAG query — yields (event, data) tuples for SSE."""
        import json as _json

        if not self._is_indexed:
            logger.info("Index not in memory, attempting to load for session: %s", session_id)
            if not self.load_indexes(session_id=session_id):
                yield ("error", {"message": "No indexes found. Please upload a document for this session."})
                return

        # Session management
        if session_id is None:
            session_id = self._memory.create_session()

        yield ("session", {"session_id": session_id})

        logger.info("STREAM QUERY: '%s'  (session=%s)", question, session_id)

        # Track entities
        entity_tracker = self._get_entity_tracker(session_id)
        entity_tracker.track(question)

        try:
            # 1–6: Retrieval pipeline
            history = self._memory.get_history(session_id)
            rewriter = self._get_query_rewriter()
            rewritten_query = rewriter.rewrite(question, history)
            embedder = self._get_embedder()
            query_embedding = embedder.encode_query(rewritten_query)
        except Exception as e:
            logger.error("Preprocessing failed: %s", e, exc_info=True)
            yield ("error", {"message": f"Query processing failed: {str(e)}"})
            return
        
        if not self._hybrid:
            yield ("error", {"message": "Search index is unavailable. Please re-upload your document."})
            return
            
        is_summary = any(w in question.lower() for w in ["summary", "summarize", "overview", "outline", "what is this document"])

        if is_summary:
            logger.info("Summary query detected in stream. Bypassing standard retrieval.")
            parent_chunks = self._chunk_store.parent_chunks
            if len(parent_chunks) <= 6:
                selected_parents = parent_chunks
            else:
                selected_parents = [
                    parent_chunks[0],
                    parent_chunks[1],
                    parent_chunks[len(parent_chunks) // 2],
                    parent_chunks[-2],
                    parent_chunks[-1]
                ]
            
            parent_contexts = [
                ParentContext(parent_chunk=p, child_ids=["summary"], source_child_scores={"summary": 1.0})
                for p in selected_parents
            ]
            
            confidence = ConfidenceResult(
                score=1.0, level=ConfidenceLevel.HIGH, explanation="Summary request bypass"
            )
        else:
            hybrid_results = self._hybrid.search(query_embedding, rewritten_query)

            if not hybrid_results:
                low_msg = self._formatter.LOW_CONFIDENCE_RESPONSE
                yield ("token", {"token": low_msg})
                yield ("done", {"points": [], "full_answer": low_msg, "confidence": "LOW", "score": 0.0})
                self._memory.add_turn(session_id, question, low_msg, "LOW", 0.0)
                return

            chunk_ids = [r.chunk_id for r in hybrid_results]
            chunk_texts = []
            for cid in chunk_ids:
                chunk = self._chunk_store.get_chunk_by_id(cid)
                chunk_texts.append(chunk.text if chunk else "")

            reranker = self._get_reranker()
            rerank_results = reranker.rerank(rewritten_query, chunk_ids, chunk_texts)

            dense_scores = [r.dense_score for r in hybrid_results if r.dense_score is not None]
            sparse_scores = [r.sparse_score for r in hybrid_results if r.sparse_score is not None]
            reranker_scores = [r.reranker_score for r in rerank_results]

            raw_scores = RawScores(
                dense_scores=dense_scores,
                sparse_scores=sparse_scores,
                reranker_scores=reranker_scores,
            )
            confidence = self._confidence.score(raw_scores)

            # Parent context expansion
            reranked_ids = [r.chunk_id for r in rerank_results]
            child_score_map = {r.chunk_id: r.reranker_score for r in rerank_results}
            parent_contexts = self._parent_retriever.expand(reranked_ids, child_score_map)

        context_parts = []
        evidence_snippets = []
        for pc in parent_contexts:
            p = pc.parent_chunk
            context_parts.append(f"[Page {p.page_number} | Doc: {p.document_id}]\n{p.text}")
            evidence_snippets.append({
                "page": p.page_number,
                "document_id": p.document_id,
                "text": p.text[:300] + "..." if len(p.text) > 300 else p.text,
                "score": max(pc.source_child_scores.values()) if pc.source_child_scores else 1.0,
            })

        context = "\n\n---\n\n".join(context_parts)

        # Safety check: if we have no context, don't even call LLM
        if not context.strip():
            logger.warning("Retrieval returned results but parent expansion yielded NO context!")
            low_msg = self._formatter.LOW_CONFIDENCE_RESPONSE
            yield ("token", {"token": low_msg})
            yield ("done", {"points": [], "full_answer": low_msg, "confidence": "LOW", "score": confidence.score})
            self._memory.add_turn(session_id, question, low_msg, "LOW", confidence.score)
            return
        if confidence.level == ConfidenceLevel.LOW:
            low_msg = self._formatter.LOW_CONFIDENCE_RESPONSE
            yield ("token", {"token": low_msg})
            yield ("done", {"points": [], "full_answer": low_msg, "confidence": "LOW", "score": confidence.score})
            self._memory.add_turn(session_id, question, low_msg, "LOW", confidence.score)
            return

        history_str = "\n".join([f"User: {q}\nAI: {a}" for q, a in history]) if history else "No previous history."
        num_chunks = len(parent_contexts)
        unique_pages = len(set(p.parent_chunk.page_number for p in parent_contexts))

        safe_context = context.replace("{", "{{").replace("}", "}}")
        safe_query = rewritten_query.replace("{", "{{").replace("}", "}}")
        safe_history = history_str.replace("{", "{{").replace("}", "}}")

        if confidence.level == ConfidenceLevel.HIGH:
            prompt = AnswerFormatter.HIGH_CONFIDENCE_PROMPT.format(
                context=safe_context, query=safe_query,
                num_chunks=num_chunks, num_pages=unique_pages,
                history=safe_history
            )
        else:
            prompt = AnswerFormatter.MEDIUM_CONFIDENCE_PROMPT.format(
                context=safe_context, query=safe_query, history=safe_history
            )

        # Stream the LLM response
        if "gemini" in model.lower():
            llm = self._get_gemini()
        else:
            llm = self._get_groq()
            
        full_answer = []

        try:
            logger.info("Calling %s stream...", model)
            
            top_k_str = "**Top Retrieved Sources used for generation:**\n\n"
            for pc in parent_contexts:
                snippet = pc.parent_chunk.text.replace('\n', ' ')[:100]
                top_k_str += f"- **Page {pc.parent_chunk.page_number}** (Doc: {pc.parent_chunk.document_id}): {snippet}...\n"
            top_k_str += "\n---\n\n"
            
            yield ("token", {"token": top_k_str})
            full_answer.append(top_k_str)
            
            token_count = 0
            # Choose system prompt based on query type (mirrored from non-streaming path)
            is_numeric_q = self._hybrid._is_numerical_query(rewritten_query) if self._hybrid else False
            stream_system_prompt = (
                AnswerFormatter.FINANCIAL_AUDITOR_SYSTEM_PROMPT
                if is_numeric_q
                else AnswerFormatter.GENERAL_SYSTEM_PROMPT
            )
            if is_numeric_q:
                logger.info("Financial auditor system prompt activated for streaming query")

            for token in llm.generate_stream(
                system_prompt=stream_system_prompt,
                user_prompt=prompt,
                model=model,
            ):
                full_answer.append(token)
                token_count += 1
                yield ("token", {"token": token})
            
            logger.info("%s stream complete. Generated %d tokens", model, token_count)
            
            if token_count == 0:
                logger.warning("%s returned ZERO tokens!", model)
                msg = "The model returned an empty response. This might be a temporary API issue."
                yield ("token", {"token": msg})
                full_answer.append(msg)

        except Exception as e:
            logger.error("LLM Generation failed: %s", e, exc_info=True)
            yield ("error", {"message": f"LLM Generation failed: {str(e)}"})
            return

        full_text = "".join(full_answer)

        # Extract citations for points
        try:
            from llm.answer_formatter import extract_citations
            citations = extract_citations(full_text)
            points = [{"text": c.text_snippet[:150] if c.text_snippet else "", "page": c.page} for c in citations]
        except Exception as cit_err:
            logger.warning("Citation extraction failed: %s", cit_err)
            points = []

        yield ("done", {
            "points": points,
            "full_answer": full_text,
            "confidence": confidence.level.value,
            "score": confidence.score
        })

        # Persist to memory
        try:
            self._memory.add_turn(
                session_id, question, full_text,
                confidence.level.value, confidence.score, points=points,
            )
        except Exception as mem_err:
            logger.warning("Failed to save to memory: %s", mem_err)

        logger.info("Stream response complete: level=%s score=%.4f", confidence.level.value, confidence.score)

    def create_session(self) -> str:
        """Create a new conversation session."""
        return self._memory.create_session()

    def get_session_history(self, session_id: str):
        """Retrieve session history."""
        return self._memory.get_session(session_id)

