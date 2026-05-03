# ⚡ PowerMind — Production-Grade RAG Pipeline

A modular Retrieval-Augmented Generation system with hybrid search (FAISS + BM25), cross-encoder reranking, **3-level confidence scoring**, and multi-turn conversational memory.

## 🏗️ Architecture

```
PDF Input → PyMuPDF → Smart Chunker → Embedder (E5-large-v2) → FAISS + BM25
                                                                     ↓
User Query → Query Rewriter → Hybrid Search → RRF Fusion → Reranker
                                                                     ↓
                                              Confidence Scorer (3-Level) →
                                              ├── HIGH  → LLM Answer + Citations
                                              ├── MEDIUM → Clarifying Question
                                              └── LOW   → Safe Refusal
```

## 🎯 3-Level Confidence System

| Level | Condition | Action |
|-------|-----------|--------|
| 🟢 **HIGH** | `score ≥ 0.65` | Generate grounded answer with `[pX]` citations |
| 🟡 **MEDIUM** | `0.30 ≤ score < 0.65` | Ask clarifying follow-up, show partial context |
| 🔴 **LOW** | `score < 0.30` | Safe refusal — no hallucination |

**Formula:** `C = 0.35 × dense + 0.15 × sparse + 0.50 × reranker` (all normalized to [0,1])

## 📦 Project Structure

```
PowerMind/
├── config/         # YAML config + Pydantic settings
├── ingestion/      # PyMuPDF PDF processor
├── chunking/       # Child (300 tok) + Parent (1200 tok) chunker
├── embedding/      # E5-large-v2 sentence embeddings
├── retrieval/      # FAISS, BM25, Hybrid RRF, Parent expansion
├── reranking/      # Cross-encoder reranker
├── confidence/     # 3-level confidence scorer ← KEY MODULE
├── llm/            # Groq client, query rewriter, grounding guard
├── memory/         # Conversation memory + entity tracking
├── api/            # FastAPI server + routes + schemas
├── pipeline/       # End-to-end RAG orchestrator
├── cli.py          # CLI entry point
└── main.py         # API server entry point
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set API Key

PowerMind uses Groq for fast LLM inference (with LLaMA-3.3-70B). You need an API key from [Groq Console](https://console.groq.com/).

Create a `.env` file in the root directory and add your key:

```env
GROQ_API_KEY="your_api_key_here"
```

### 3. Ingest Documents

```bash
# CLI
python cli.py ingest ./docs/

# With debug
python cli.py --debug ingest ./path/to/pdfs/
```

### 4. Query

```bash
# Single query
python cli.py query "What are the main findings?"

# Interactive REPL
python cli.py repl
```

### 5. API Server

```bash
# Start server
python main.py
# or
uvicorn main:app --reload

# Endpoints:
# POST /api/v1/ingest   — Upload PDFs
# POST /api/v1/query    — Ask questions
# GET  /api/v1/sessions/{id} — View history
# GET  /api/v1/health   — Health check
```

## 📡 API Examples

### Ingest
```bash
curl -X POST http://localhost:8000/api/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{"paths": ["./docs/research.pdf"]}'
```

### Query
```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What methodology was used?", "debug": true}'
```

## 🔧 Configuration

All parameters are tunable in `config/config.yaml`:

- **Confidence thresholds:** `t_high`, `t_low`
- **Confidence weights:** `dense`, `sparse`, `reranker`
- **Chunk sizes:** `child_chunk_tokens`, `parent_chunk_tokens`
- **Retrieval top-k:** Per-stage top-k values
- **LLM models:** Primary and fallback model names

## 🧪 Example Scenarios

### 🟢 HIGH Confidence
```
❓ "What were the three main conclusions of the study?"
🟢 [HIGH] (score: 0.82)
💬 The study reached three main conclusions: ... [p7] ... [p12]
```

### 🟡 MEDIUM Confidence
```
❓ "Tell me about the process"
🟡 [MEDIUM] (score: 0.45)
💬 Your question could refer to several processes discussed in the document:
   1. Data collection process (pages 4-6)
   2. Analysis methodology (pages 8-10)
   Could you specify which process you're asking about?
```

### 🔴 LOW Confidence
```
❓ "What is the capital of France?"
🔴 [LOW] (score: 0.08)
💬 I don't have enough information in the provided documents to answer this question.
```

## 🧰 Tech Stack

| Component | Technology |
|-----------|-----------|
| PDF Extraction | PyMuPDF (fitz) |
| Embeddings | intfloat/e5-large-v2 |
| Dense Index | FAISS (IndexFlatIP) |
| Sparse Index | BM25Okapi |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| LLM | Groq (LLaMA-3.3-70B + Mixtral-8x7B fallback) |
| API | FastAPI + Uvicorn |
| Config | Pydantic + YAML |

## 📄 License

MIT
