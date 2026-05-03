"""
PowerMind — CLI Entry Point
Command-line interface for ingestion, querying, and interactive REPL.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).parent))

from config.settings import setup_logging, get_settings
from pipeline.rag_pipeline import RAGPipeline


def cmd_ingest(args):
    """Ingest PDFs into the pipeline."""
    pipeline = RAGPipeline(debug=args.debug)
    result = pipeline.ingest(args.paths)
    print("\n✅ Ingestion Complete")
    print(json.dumps(result, indent=2))


def cmd_query(args):
    """Run a single query."""
    pipeline = RAGPipeline(debug=args.debug)
    answer = pipeline.query(args.question, session_id=args.session)

    print(f"\n{'=' * 60}")
    print(f"Confidence: {answer.confidence_level.value} ({answer.confidence_score:.4f})")
    print(f"{'=' * 60}")
    print(f"\n{answer.answer}\n")

    if answer.citations:
        print("Citations:")
        for c in answer.citations:
            print(f"  • Page {c.page}" + (f" (chunk: {c.chunk_id})" if c.chunk_id else ""))

    if answer.evidence_snippets:
        print("\nEvidence Snippets:")
        for e in answer.evidence_snippets:
            print(f"  [Page {e['page']}] (score: {e['score']:.4f})")
            print(f"    {e['text'][:150]}...")

    if answer.debug_info and args.debug:
        print("\nDebug Info:")
        print(json.dumps(answer.debug_info, indent=2, default=str))


def cmd_repl(args):
    """Interactive REPL mode."""
    pipeline = RAGPipeline(debug=args.debug)
    session_id = pipeline.create_session()

    print("=========================================================")
    print("|           PowerMind — Interactive RAG REPL          |")
    print("|  Type your questions. Commands: /quit /debug /new   |")
    print("=========================================================")
    print(f"  Session: {session_id}\n")

    debug = args.debug

    while True:
        try:
            question = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question == "/quit":
            print("Goodbye!")
            break
        if question == "/debug":
            debug = not debug
            pipeline.debug = debug
            print(f"  Debug mode: {'ON' if debug else 'OFF'}")
            continue
        if question == "/new":
            session_id = pipeline.create_session()
            print(f"  New session: {session_id}")
            continue

        try:
            answer = pipeline.query(question, session_id=session_id)

            print(f"\n[{answer.confidence_level.value}] "
                  f"(score: {answer.confidence_score:.4f})")
            print(f"\n{answer.answer}\n")

            if answer.citations:
                refs = ", ".join(f"p{c.page}" for c in answer.citations)
                print(f"  Refs: {refs}")

            if debug and answer.debug_info:
                print(f"  Debug: {json.dumps(answer.debug_info, indent=2, default=str)}")

            print()

        except Exception as e:
            print(f"  Error: {e}\n")


def main():
    parser = argparse.ArgumentParser(
        prog="powermind",
        description="PowerMind — Production-Grade RAG Pipeline",
    )
    parser.add_argument("--debug", action="store_true", help="Enable debug output")
    subparsers = parser.add_subparsers(dest="command")

    # Ingest
    p_ingest = subparsers.add_parser("ingest", help="Ingest PDF documents")
    p_ingest.add_argument("paths", nargs="+", help="PDF files or directories")
    p_ingest.set_defaults(func=cmd_ingest)

    # Query
    p_query = subparsers.add_parser("query", help="Ask a question")
    p_query.add_argument("question", help="Your question")
    p_query.add_argument("--session", default=None, help="Session ID")
    p_query.set_defaults(func=cmd_query)

    # REPL
    p_repl = subparsers.add_parser("repl", help="Interactive REPL mode")
    p_repl.set_defaults(func=cmd_repl)

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        sys.exit(1)

    setup_logging()
    args.func(args)


if __name__ == "__main__":
    main()
