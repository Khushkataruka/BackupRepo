import os
import asyncio
from api.routes import get_pipeline
from config.settings import get_settings

def main():
    # Let's ingest a document
    pipeline = get_pipeline("1")
    
    # Check if there is a document in data/uploads/1
    # We can just create a dummy document and ingest it
    with open("dummy.pdf", "wb") as f:
        # Actually I can't easily create a valid PDF with text this way, 
        # let's just write a dummy text file if pipeline supports txt?
        # No, it expects PDF. I'll use fitz to create one.
        import fitz
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 50), "Adani's total revenue is 100 billion dollars.")
        doc.save("dummy.pdf")
        
    print("Ingesting dummy.pdf...")
    try:
        pipeline.ingest(["dummy.pdf"], force=True)
        print("Ingestion complete. is_indexed =", pipeline._is_indexed)
        
        print("Testing query_stream...")
        for event, data in pipeline.query_stream("what is the total revenue?", session_id="test_session"):
            print("Event:", event)
            print("Data:", data)
    except Exception as e:
        print("Failed:", e)

if __name__ == "__main__":
    main()
