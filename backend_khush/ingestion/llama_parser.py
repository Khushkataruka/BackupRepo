"""
PowerMind — LlamaParse Ingestion
Uses LlamaParse to extract text, tables, and layouts accurately from PDFs as Markdown.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List
import nest_asyncio

from llama_parse import LlamaParse
from config.settings import get_settings
from ingestion.pdf_processor import ProcessedDocument, DocumentPage

logger = logging.getLogger(__name__)

# Apply nest_asyncio to allow LlamaParse to run in an existing event loop
nest_asyncio.apply()


class LlamaParseProcessor:
    """Processes PDFs using LlamaParse for precise layout and table extraction."""

    def __init__(self) -> None:
        cfg = get_settings().ingestion
        self.supported_formats = set(cfg.supported_extensions)
        
        self.api_key = os.getenv("LLAMA_CLOUD_API_KEY")
        if not self.api_key:
            raise ValueError("LLAMA_CLOUD_API_KEY environment variable is missing. Cannot initialize LlamaParse.")
            
        logger.info("Initializing LlamaParse with result_type=markdown")
        self.parser = LlamaParse(
            api_key=self.api_key,
            result_type="markdown",
            verbose=False,
            # we can add additional kwargs here if needed
        )

    def process_file(self, file_path: Path) -> ProcessedDocument:
        """Process a single document using LlamaParse."""
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
            
        if file_path.suffix.lower() not in self.supported_formats:
            raise ValueError(f"Unsupported format: {file_path.suffix}")
            
        logger.info("Processing %s with LlamaParse...", file_path.name)
        
        # llama_parse returns a list of LlamaIndex Document objects
        llama_docs = self.parser.load_data(str(file_path))
        
        pages: List[DocumentPage] = []
        doc_id = file_path.stem[:16]
        
        for i, doc in enumerate(llama_docs):
            page_num_str = doc.metadata.get("page_label", str(i + 1))
            try:
                page_num = int(page_num_str)
            except ValueError:
                page_num = i + 1
            
            pages.append(DocumentPage(
                text=doc.text,
                page_number=page_num,
                images=[],  # LlamaParse handles images natively by converting to text/markdown if configured
                tables=[]   # Tables are already beautifully formatted as markdown within the text
            ))
            
        logger.info("Extracted %d pages/sections from %s", len(pages), file_path.name)
        
        return ProcessedDocument(
            document_id=doc_id,
            source_path=str(file_path),
            total_pages=len(pages),
            pages=pages
        )

    def process_directory(self, dir_path: Path) -> List[ProcessedDocument]:
        """Process all supported documents in a directory."""
        if not dir_path.is_dir():
            raise NotADirectoryError(f"Not a directory: {dir_path}")

        documents = []
        for file_path in dir_path.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in self.supported_formats:
                try:
                    documents.append(self.process_file(file_path))
                except Exception as e:
                    logger.error("Failed to process %s: %s", file_path, e)

        return documents
