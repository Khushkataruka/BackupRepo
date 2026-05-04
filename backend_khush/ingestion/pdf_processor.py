"""
PowerMind — PDF Processor
High-performance PDF text extraction using PyMuPDF (fitz) with table detection.
Handles multi-column layouts, tables (via find_tables), and scanned images (via EasyOCR).
"""

from __future__ import annotations

import hashlib
import io
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import fitz  # PyMuPDF
from PIL import Image

from config.settings import get_settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# EasyOCR — scanned-page fallback
# ---------------------------------------------------------------------------
try:
    import easyocr
    import numpy as np
    EASYOCR_AVAILABLE = True
    _easyocr_reader = None
except ImportError:
    EASYOCR_AVAILABLE = False
    logger.warning("easyocr not installed — OCR fallback disabled. pip install easyocr")


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class DocumentPage:
    """Represents a single extracted page from a PDF."""
    text: str
    page_number: int          # 1-indexed
    document_id: str = ""
    source_path: str = ""
    images: List[str] = field(default_factory=list)
    tables: List[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


@dataclass
class ProcessedDocument:
    """Full result of processing one PDF."""
    document_id: str
    source_path: str
    pages: List[DocumentPage]
    total_pages: int
    title: Optional[str] = None


# ---------------------------------------------------------------------------
# Header / Footer removal heuristic
# ---------------------------------------------------------------------------

_HEADER_FOOTER_PATTERN = re.compile(
    r'^\s*(?:page\s*\d+|\d+\s*of\s*\d+|©.*|confidential.*|draft.*)\s*$',
    re.IGNORECASE | re.MULTILINE,
)


def _remove_headers_footers(text: str) -> str:
    """Strip common header/footer lines."""
    lines = text.split('\n')
    if len(lines) <= 4:
        return text
    cleaned: list[str] = []
    for i, line in enumerate(lines):
        if (i < 2 or i >= len(lines) - 2) and _HEADER_FOOTER_PATTERN.match(line):
            continue
        cleaned.append(line)
    return '\n'.join(cleaned)


def _generate_doc_id(path: str) -> str:
    """Deterministic document ID from file path + size."""
    p = Path(path)
    raw = f"{p.name}:{p.stat().st_size}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# PyMuPDF Page Parser (with Table Detection)
# ---------------------------------------------------------------------------

def _parse_page_with_pymupdf(page: fitz.Page) -> str:
    """
    Extract text and tables from a page using PyMuPDF.
    Tables are converted to Markdown format.
    """
    # 1. Detect and extract tables
    tables_md = []
    table_rects = []
    try:
        tabs = page.find_tables()
        for tab in tabs:
            df = tab.to_pandas()
            if not df.empty:
                # Convert to markdown
                md = df.to_markdown(index=False)
                tables_md.append(md)
                table_rects.append(tab.bbox)
    except Exception as e:
        logger.warning("Table detection failed on page %d: %s", page.number + 1, e)

    # 2. Extract text, ignoring areas where tables were found to avoid duplication
    # We use 'blocks' to get more structural information
    blocks = page.get_text("blocks", sort=True)
    page_content = []
    
    # Simple strategy: append table markdown at the end of the text,
    # or try to interleave if we wanted to be more precise.
    # For now, we'll extract all text and append tables.
    raw_text = page.get_text("text", sort=True)
    
    if tables_md:
        combined = raw_text + "\n\n### Tables\n\n" + "\n\n".join(tables_md)
        return combined.strip()
    
    return raw_text.strip()


# ---------------------------------------------------------------------------
# EasyOCR helper
# ---------------------------------------------------------------------------

def _ocr_page_with_easyocr(page: fitz.Page, page_num: int) -> str:
    """Use EasyOCR to extract text from a rendered PDF page image."""
    global _easyocr_reader

    if not EASYOCR_AVAILABLE:
        logger.warning("easyocr not available — skipping OCR for page %d", page_num)
        return ""

    try:
        if _easyocr_reader is None:
            logger.info("Initializing EasyOCR reader...")
            _easyocr_reader = easyocr.Reader(['en'])

        pix = page.get_pixmap(dpi=200)
        img_bytes = pix.tobytes("png")
        pil_image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img_array = np.array(pil_image)

        result = _easyocr_reader.readtext(img_array, detail=0, paragraph=True)
        raw_text = "\n\n".join(result).strip()

        if raw_text:
            return raw_text

    except Exception as e:
        logger.error("EasyOCR failed for page %d: %s", page_num, e)

    return ""


# ---------------------------------------------------------------------------
# Main processor
# ---------------------------------------------------------------------------

class PDFProcessor:
    """Extract text from PDFs using only PyMuPDF with EasyOCR fallback."""

    def __init__(self) -> None:
        self.cfg = get_settings().ingestion

    def process_file(self, pdf_path: str | Path) -> ProcessedDocument:
        """Process a single PDF file and return structured pages."""
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        
        doc_id = _generate_doc_id(str(pdf_path))
        logger.info("Processing PDF with PyMuPDF: %s (doc_id=%s)", pdf_path.name, doc_id)

        doc = fitz.open(str(pdf_path))
        pages: List[DocumentPage] = []
        total_pages = len(doc)
        title = doc.metadata.get("title") if doc.metadata else None
        
        for page_num in range(total_pages):
            page = doc[page_num]
            human_page_no = page_num + 1
            ocr_used = False

            # Extract text and tables
            text = _parse_page_with_pymupdf(page)

            if self.cfg.remove_headers_footers:
                text = _remove_headers_footers(text)

            # Collapse excessive blank lines
            text = re.sub(r'\n{3,}', '\n\n', text).strip()

            # ── EasyOCR fallback for scanned/image-only pages ────────────
            if len(text) < self.cfg.min_page_chars:
                logger.info("Page %d low text (%d chars) — trying OCR...", human_page_no, len(text))
                ocr_text = _ocr_page_with_easyocr(page, human_page_no)
                if len(ocr_text) >= self.cfg.min_page_chars:
                    text = ocr_text
                    ocr_used = True

            pages.append(DocumentPage(
                text=text,
                page_number=human_page_no,
                document_id=doc_id,
                source_path=str(pdf_path),
                metadata={
                    "char_count": len(text),
                    "word_count": len(text.split()),
                    "ocr": ocr_used,
                    "parser": "pymupdf",
                },
            ))

        doc.close()
        logger.info("Extracted %d pages from %s", len(pages), pdf_path.name)

        return ProcessedDocument(
            document_id=doc_id,
            source_path=str(pdf_path),
            pages=pages,
            total_pages=total_pages,
            title=title,
        )

    def process_directory(self, dir_path: str | Path) -> List[ProcessedDocument]:
        """Process all PDFs in a directory."""
        dir_path = Path(dir_path)
        pdf_files = sorted(dir_path.glob("**/*.pdf"))
        results = []
        for pdf_file in pdf_files:
            try:
                results.append(self.process_file(pdf_file))
            except Exception as e:
                logger.error("Failed to process %s: %s", pdf_file, e)
        return results
