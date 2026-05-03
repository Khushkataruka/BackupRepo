"""
PowerMind — Main Entry Point (API Server)
Run with: uvicorn main:app --reload
"""

import uvicorn
from config.settings import get_settings, setup_logging

setup_logging()

# Import the app instance
from api.server import app  # noqa: E402

if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "main:app",
        host=settings.api.host,
        port=settings.api.port,
        reload=True,
    )
