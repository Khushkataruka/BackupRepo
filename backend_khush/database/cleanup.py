"""
PowerMind — Document Cleanup
Deletes expired documents (>30 days) from both the database and filesystem.
"""

from __future__ import annotations

import logging
import shutil
from datetime import datetime
from pathlib import Path

from sqlalchemy.orm import Session

from database.models import Document

logger = logging.getLogger(__name__)


def cleanup_expired_documents(db: Session) -> int:
    """Delete documents past their expiry date. Returns count deleted."""
    now = datetime.utcnow()
    expired = db.query(Document).filter(Document.expires_at < now).all()

    if not expired:
        logger.info("No expired documents to clean up.")
        return 0

    count = 0
    for doc in expired:
        # Remove file from disk
        file_path = Path(doc.file_path)
        if file_path.exists():
            file_path.unlink()
            logger.info("Deleted expired file: %s", file_path)

        # Remove per-user index directory if it becomes empty
        user_dir = file_path.parent
        if user_dir.exists() and not any(user_dir.iterdir()):
            shutil.rmtree(user_dir, ignore_errors=True)

        db.delete(doc)
        count += 1

    db.commit()
    logger.info("Cleaned up %d expired documents.", count)
    return count
