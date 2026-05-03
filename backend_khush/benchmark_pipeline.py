import time
import logging
import argparse
import sys
import os
from functools import wraps
from unittest.mock import patch
import matplotlib.pyplot as plt

# Ensure the backend_khush directory is in sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from pipeline.rag_pipeline import RAGPipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("pipeline_timing.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("Benchmark")

timing_results = []

def time_it(step_name):
    def decorator(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            start_time = time.time()
            result = func(self, *args, **kwargs)
            end_time = time.time()
            elapsed = end_time - start_time
            logger.info(f"Step '{step_name}' took {elapsed:.4f} seconds")
            timing_results.append({"step": step_name, "time": elapsed})
            return result
        return wrapper
    return decorator

# Paths to patch
PATCHES = {
    # Ingestion steps
    "PDF Processing (File)": "ingestion.pdf_processor.PDFProcessor.process_file",
    "Smart Chunking": "chunking.smart_chunker.SmartChunker.chunk_documents",
    "Passage Embedding": "embedding.embedder.Embedder.encode_passages",
    "FAISS Index Build": "retrieval.faiss_index.FAISSIndex.build",
    "BM25 Index Build": "retrieval.bm25_index.BM25Index.build",
    
    # Query steps
    "Query Rewriting": "llm.query_rewriter.QueryRewriter.rewrite",
    "Query Embedding": "embedding.embedder.Embedder.encode_query",
    "Hybrid Retrieval": "retrieval.hybrid.HybridRetriever.search",
    "Reranking": "reranking.reranker.Reranker.rerank",
    "Confidence Scoring": "confidence.scorer.ConfidenceScorer.score",
    "Parent Expansion": "retrieval.parent_retriever.ParentRetriever.expand",
    "LLM Generation": "llm.groq_client.GroqClient.generate"
}

def create_plot():
    if not timing_results:
        logger.warning("No timing results to plot.")
        return
        
    steps = [r["step"] for r in timing_results]
    times = [r["time"] for r in timing_results]
    
    plt.figure(figsize=(10, 6))
    bars = plt.barh(steps, times, color='skyblue')
    plt.xlabel('Time (seconds)')
    plt.title('RAG Pipeline Step Execution Times')
    plt.gca().invert_yaxis()  # Match the execution order
    
    # Add values on the bars
    for bar in bars:
        width = bar.get_width()
        plt.text(width + 0.05, bar.get_y() + bar.get_height()/2, 
                 f'{width:.4f}s', ha='left', va='center')
                 
    plt.tight_layout()
    plt.savefig('pipeline_timing.png')
    logger.info("Plot saved to pipeline_timing.png")

def main():
    parser = argparse.ArgumentParser(description="Benchmark RAG Pipeline")
    parser.add_argument("--query", type=str, default="What are the key highlights?", help="Test query")
    parser.add_argument("--pdf", type=str, help="Optional: PDF file to ingest first")
    args = parser.parse_args()

    # Check if matplotlib is installed
    try:
        import matplotlib
    except ImportError:
        logger.error("matplotlib is not installed. Please install it using 'pip install matplotlib' for visual plots.")
        sys.exit(1)

    # Apply patches
    patches = []
    for step_name, func_path in PATCHES.items():
        try:
            module_path, class_name, func_name = func_path.rsplit('.', 2)
            module = __import__(module_path, fromlist=[class_name])
            cls = getattr(module, class_name)
            original_func = getattr(cls, func_name)
            
            p = patch.object(cls, func_name, new=time_it(step_name)(original_func))
            p.start()
            patches.append(p)
        except Exception as e:
            logger.warning(f"Could not patch {func_path}: {e}")

    try:
        pipeline = RAGPipeline(debug=True)
        
        if args.pdf:
            logger.info(f"Ingesting PDF: {args.pdf}")
            # Ingestion steps could also be patched if requested, but focusing on query pipeline first
            pipeline.ingest([args.pdf])
            
        logger.info(f"Running query: {args.query}")
        result = pipeline.query(args.query)
        logger.info(f"Answer generated. Confidence: {result.confidence_score}")
        
    finally:
        for p in patches:
            p.stop()
            
    create_plot()

if __name__ == "__main__":
    main()
