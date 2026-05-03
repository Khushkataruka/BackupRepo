"""
PowerMind — PDF Processor
Layout-aware PDF text extraction using PyMuPDF (fitz).
Falls back to Tesseract OCR for scanned/image-only pages.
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

# Try importing easyocr at module level
try:
    import easyocr
    import numpy as np
    EASYOCR_AVAILABLE = True
    # We initialize the reader lazily to save memory if OCR isn't needed immediately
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

    # Remove first and last 2 lines if they look like headers/footers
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
# EasyOCR helper (local, free, high accuracy)
# ---------------------------------------------------------------------------

def _ocr_page_with_easyocr(page: fitz.Page, page_num: int) -> str:
    """Use EasyOCR to extract text from a rendered PDF page image.
    
    Runs entirely locally using PyTorch — no system dependencies like Tesseract required.
    Returns raw OCR text directly without LLM post-processing for speed.
    """
    global _easyocr_reader
    
    if not EASYOCR_AVAILABLE:
        logger.warning("easyocr not available — skipping OCR for page %d", page_num)
        return ""

    try:
        if _easyocr_reader is None:
            logger.info("Initializing EasyOCR reader (this happens once)...")
            _easyocr_reader = easyocr.Reader(['en'])

        # Render page to image at 200 DPI
        pix = page.get_pixmap(dpi=200)
        img_bytes = pix.tobytes("png")
        pil_image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        
        # EasyOCR expects a numpy array
        img_array = np.array(pil_image)

        # Run EasyOCR
        result = _easyocr_reader.readtext(img_array, detail=0, paragraph=True)
        raw_text = "\n\n".join(result).strip()

        if raw_text:
            logger.info("EasyOCR extracted %d chars from page %d", len(raw_text), page_num)
            return raw_text

    except Exception as e:
        logger.error("EasyOCR failed for page %d: %s", page_num, e)
        return ""


# ---------------------------------------------------------------------------
# Main processor
# ---------------------------------------------------------------------------

class PDFProcessor:
    """Extract text from PDFs with layout awareness and EasyOCR fallback."""

    def __init__(self) -> None:
        self.cfg = get_settings().ingestion

    def process_file(self, pdf_path: str | Path) -> ProcessedDocument:
        """Process a single PDF file and return structured pages."""
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        if pdf_path.suffix.lower() not in self.cfg.supported_extensions:
            raise ValueError(f"Unsupported file type: {pdf_path.suffix}")

        doc_id = _generate_doc_id(str(pdf_path))
        logger.info("Processing PDF: %s  (doc_id=%s)", pdf_path.name, doc_id)

        doc = fitz.open(str(pdf_path))
        pages: List[DocumentPage] = []
        total_pages = len(doc)
        title = doc.metadata.get("title") if doc.metadata else None

        ocr_used = False

        for page_num in range(total_pages):
            page = doc[page_num]
            # Layout-aware extraction: use "blocks" sort for reading order
            text = page.get_text("text", sort=True)

            if self.cfg.remove_headers_footers:
                text = _remove_headers_footers(text)

            # Clean up excessive whitespace
            text = re.sub(r'\n{3,}', '\n\n', text).strip()

            # If text extraction yields too little, try EasyOCR
            if len(text) < self.cfg.min_page_chars:
                logger.info("Page %d has only %d chars — trying EasyOCR...",
                            page_num + 1, len(text))
                ocr_text = _ocr_page_with_easyocr(page, page_num + 1)
                if len(ocr_text) >= self.cfg.min_page_chars:
                    text = ocr_text
                    ocr_used = True
                else:
                    logger.debug("Skipping page %d (still too short after OCR: %d chars)",
                                 page_num + 1, len(ocr_text))
                    continue

            # Render full page as an image for hover preview
            img_dir = Path("frontend/images")
            img_dir.mkdir(parents=True, exist_ok=True)
            try:
                pix = page.get_pixmap(dpi=100)
                image_filename = f"{doc_id}_p{page_num+1}_preview.png"
                image_path = img_dir / image_filename
                pix.save(str(image_path))
            except Exception as e:
                logger.warning("Failed to render preview for page %d: %s", page_num+1, e)

            pages.append(DocumentPage(
                text=text,
                page_number=page_num + 1,
                document_id=doc_id,
                source_path=str(pdf_path),
                metadata={
                    "char_count": len(text),
                    "word_count": len(text.split()),
                    "ocr": ocr_used,
                },
            ))

        doc.close()

        if ocr_used:
            logger.info("Used EasyOCR for scanned pages in %s", pdf_path.name)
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
        if not dir_path.is_dir():
            raise NotADirectoryError(f"Not a directory: {dir_path}")

        results: List[ProcessedDocument] = []
        pdf_files = sorted(dir_path.glob("**/*.pdf"))
        logger.info("Found %d PDF files in %s", len(pdf_files), dir_path)

        for pdf_file in pdf_files:
            try:
                result = self.process_file(pdf_file)
                results.append(result)
            except Exception as e:
                logger.error("Failed to process %s: %s", pdf_file, e)

        return results
