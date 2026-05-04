
import sys
import os
import logging
from pathlib import Path

# Add the project root to sys.path
sys.path.append(os.getcwd())

from pipeline.rag_pipeline import RAGPipeline
from config.settings import setup_logging

def test_rag_query():
    setup_logging()
    session_id = "fbd2a5f9-dc08-416f-9dec-4b2f5cff2bc6"
    question = "what is the consolidated total income in h1-26"
    
    pipeline = RAGPipeline()
    # Mocking the session paths as in routes.py
    from config.settings import get_settings
    settings = get_settings()
    pipeline._index_dir = Path(settings.storage.index_dir) / str(session_id)
    pipeline._chunks_dir = Path(settings.storage.chunks_dir) / str(session_id)

    print(f"Testing RAG query for session {session_id}...")
    try:
        for event_type, data in pipeline.query_stream(question, session_id=session_id):
            print(f"Event: {event_type} ,Data: {data}")
    except Exception as e:
        print(f"RAG Error: {e}")

if __name__ == "__main__":
    test_rag_query()
