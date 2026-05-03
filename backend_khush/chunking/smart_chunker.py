"""
PowerMind — Smart Chunker
Two-tier chunking: child (~300 tok) + parent (~1000-1500 tok) with mapping.
"""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ingestion.pdf_processor import DocumentPage, ProcessedDocument
from config.settings import get_settings

logger = logging.getLogger(__name__)

# Rough token estimator: 1 token ≈ 4 chars (English)
CHARS_PER_TOKEN = 4


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    """A text chunk with full metadata."""
    chunk_id: str
    text: str
    document_id: str
    source_path: str
    page_number: int
    chunk_type: str            # "child" | "parent"
    parent_id: Optional[str]   # None for parent chunks
    token_count: int
    section_heading: Optional[str] = None
    metadata: dict = field(default_factory=dict)


@dataclass
class ChunkStore:
    """Container for all chunks + lookup maps."""
    child_chunks: List[Chunk]
    parent_chunks: List[Chunk]
    child_to_parent: Dict[str, str]       # child_id → parent_id
    parent_to_children: Dict[str, List[str]]  # parent_id → [child_ids]

    @property
    def all_children_texts(self) -> List[str]:
        return [c.text for c in self.child_chunks]

    @property
    def all_children_ids(self) -> List[str]:
        return [c.chunk_id for c in self.child_chunks]

    def get_parent_chunk(self, child_id: str) -> Optional[Chunk]:
        """Retrieve parent chunk for a given child."""
        parent_id = self.child_to_parent.get(child_id)
        if parent_id is None:
            return None
        for p in self.parent_chunks:
            if p.chunk_id == parent_id:
                return p
        return None

    def get_chunk_by_id(self, chunk_id: str) -> Optional[Chunk]:
        """Look up any chunk by ID."""
        for c in self.child_chunks:
            if c.chunk_id == chunk_id:
                return c
        for p in self.parent_chunks:
            if p.chunk_id == chunk_id:
                return p
        return None


# ---------------------------------------------------------------------------
# Section heading detection
# ---------------------------------------------------------------------------

_HEADING_PATTERN = re.compile(
    r'^(?:\d+\.?\s+)?[A-Z][A-Za-z\s:–\-]{3,80}$', re.MULTILINE
)


def _detect_section_heading(text: str) -> Optional[str]:
    """Try to find a section heading at the start of text."""
    lines = text.strip().split('\n')
    for line in lines[:3]:
        line = line.strip()
        if _HEADING_PATTERN.match(line) and len(line.split()) <= 12:
            return line
    return None


# ---------------------------------------------------------------------------
# Core chunker
# ---------------------------------------------------------------------------

class SmartChunker:
    """Two-tier sentence-aware chunker with child ↔ parent mapping."""

    def __init__(self) -> None:
        cfg = get_settings().chunking
        self.child_max_chars = cfg.child_chunk_tokens * CHARS_PER_TOKEN
        self.parent_max_chars = cfg.parent_chunk_tokens * CHARS_PER_TOKEN
        self.overlap_chars = cfg.chunk_overlap_tokens * CHARS_PER_TOKEN
        self.split_re = re.compile(cfg.sentence_split_pattern)

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        sentences = self.split_re.split(text)
        return [s.strip() for s in sentences if s.strip()]

    def _build_chunks(
        self,
        sentences: List[str],
        max_chars: int,
        overlap_chars: int,
        chunk_type: str,
        doc_id: str,
        source_path: str,
        page_number: int,
        parent_id: Optional[str] = None,
    ) -> List[Chunk]:
        """Build chunks from sentences with overlap."""
        chunks: List[Chunk] = []
        current: List[str] = []
        current_len = 0

        for sentence in sentences:
            sent_len = len(sentence)
            if current_len + sent_len > max_chars and current:
                # Flush current chunk
                text = ' '.join(current)
                chunk = Chunk(
                    chunk_id=uuid.uuid4().hex[:12],
                    text=text,
                    document_id=doc_id,
                    source_path=source_path,
                    page_number=page_number,
                    chunk_type=chunk_type,
                    parent_id=parent_id,
                    token_count=len(text) // CHARS_PER_TOKEN,
                    section_heading=_detect_section_heading(text),
                )
                chunks.append(chunk)

                # Overlap: keep tail sentences
                overlap_acc = 0
                overlap_start = len(current)
                for i in range(len(current) - 1, -1, -1):
                    overlap_acc += len(current[i])
                    if overlap_acc >= overlap_chars:
                        overlap_start = i
                        break
                current = current[overlap_start:]
                current_len = sum(len(s) for s in current)

            current.append(sentence)
            current_len += sent_len

        # Final chunk
        if current:
            text = ' '.join(current)
            chunks.append(Chunk(
                chunk_id=uuid.uuid4().hex[:12],
                text=text,
                document_id=doc_id,
                source_path=source_path,
                page_number=page_number,
                chunk_type=chunk_type,
                parent_id=parent_id,
                token_count=len(text) // CHARS_PER_TOKEN,
                section_heading=_detect_section_heading(text),
            ))

        return chunks

    def chunk_document(self, document: ProcessedDocument) -> ChunkStore:
        """Chunk a processed document into parent + child chunks."""
        all_text = '\n\n'.join(p.text for p in document.pages)
        sentences = self._split_sentences(all_text)

        if not sentences:
            logger.warning("No sentences found in document %s", document.document_id)
            return ChunkStore([], [], {}, {})

        # Build page mapping for sentences
        page_map = self._build_page_map(document)

        # 1) Build parent chunks
        parent_chunks = self._build_chunks(
            sentences=sentences,
            max_chars=self.parent_max_chars,
            overlap_chars=0,  # no overlap for parents
            chunk_type="parent",
            doc_id=document.document_id,
            source_path=document.source_path,
            page_number=1,
        )

        # 2) Build child chunks within each parent, with mapping
        child_chunks: List[Chunk] = []
        child_to_parent: Dict[str, str] = {}
        parent_to_children: Dict[str, List[str]] = {}

        for parent in parent_chunks:
            parent_sentences = self._split_sentences(parent.text)
            # Detect page for parent
            parent.page_number, parent_images = self._find_page(parent.text, page_map)
            parent.metadata["images"] = parent_images

            children = self._build_chunks(
                sentences=parent_sentences,
                max_chars=self.child_max_chars,
                overlap_chars=self.overlap_chars,
                chunk_type="child",
                doc_id=document.document_id,
                source_path=document.source_path,
                page_number=parent.page_number,
                parent_id=parent.chunk_id,
            )

            child_ids: List[str] = []
            for child in children:
                child.page_number, child_images = self._find_page(child.text, page_map)
                child.metadata["images"] = child_images
                child_to_parent[child.chunk_id] = parent.chunk_id
                child_ids.append(child.chunk_id)

            parent_to_children[parent.chunk_id] = child_ids
            child_chunks.extend(children)

        logger.info(
            "Chunked doc %s → %d parents, %d children",
            document.document_id, len(parent_chunks), len(child_chunks),
        )

        return ChunkStore(
            child_chunks=child_chunks,
            parent_chunks=parent_chunks,
            child_to_parent=child_to_parent,
            parent_to_children=parent_to_children,
        )

    def chunk_documents(self, documents: List[ProcessedDocument]) -> ChunkStore:
        """Chunk multiple documents and merge stores."""
        all_children: List[Chunk] = []
        all_parents: List[Chunk] = []
        all_c2p: Dict[str, str] = {}
        all_p2c: Dict[str, List[str]] = {}

        for doc in documents:
            store = self.chunk_document(doc)
            all_children.extend(store.child_chunks)
            all_parents.extend(store.parent_chunks)
            all_c2p.update(store.child_to_parent)
            all_p2c.update(store.parent_to_children)

        return ChunkStore(all_children, all_parents, all_c2p, all_p2c)

    @staticmethod
    def _build_page_map(document: ProcessedDocument) -> List[Tuple[str, int, List[str]]]:
        """Build (text_snippet, page_number, images) list for page detection."""
        return [(p.text, p.page_number, p.images) for p in document.pages]

    @staticmethod
    def _find_page(text: str, page_map: List[Tuple[str, int, List[str]]]) -> Tuple[int, List[str]]:
        """Find most likely page number and images for a chunk text."""
        snippet = text[:100]
        for page_text, page_num, images in page_map:
            if snippet[:50] in page_text:
                return page_num, images
        return 1, []  # default fallback
