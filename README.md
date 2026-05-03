# PowerMind RAG Pipeline

A high-performance full-stack Retrieval-Augmented Generation (RAG) application with persistent chat history and streaming responses. It features a React frontend with Perplexity-style inline citations and a FastAPI Python backend powered by Groq LLMs and SentenceTransformers.

## 🚀 Features

- **Streaming Responses**: Real-time token-by-token streaming with a ChatGPT-style blinking cursor, powered by Server-Sent Events (SSE).
- **Persistent Chat History**: All conversations are saved to disk and can be resumed instantly from the sidebar without re-parsing documents.
- **Multi-Document Upload**: Upload multiple PDFs simultaneously via the sidebar or the in-chat paperclip attachment button. The system performs multi-hop reasoning across all indexed documents.
- **Smart Citations**: Inline hovering citation badges that jump to the exact PDF page and highlight source text, with per-document attribution.
- **Document Management**: Uploaded documents appear as removable chips above the chat input. Documents can be removed (with automatic re-indexing) until they are used in a query.
- **Per-Session Document Tracking**: Each chat session remembers which documents were uploaded. Switching between chats restores the correct document list.
- **Multi-Model Support**: Dynamically switch between Llama 3.3 70B, Llama 3.1 8B, Gemma 2, and more from the input bar.
- **Intelligent Reranking**: Cross-encoder models for precise semantic search and confidence scoring.

## 🧠 Architecture & Pipeline

When a document is uploaded and a question is asked, the system executes the following pipeline:

1. **Ingestion & OCR**: 
   - PDFs are processed locally. If a page is scanned, **EasyOCR** extracts the raw text.
   - A fast LLM structure pass cleans the messy OCR output and formats it into pristine Markdown.
2. **Smart Chunking**: 
   - The document is split using a Parent-Child strategy. Small child chunks (300 tokens) are used for precise searching, while large parent chunks (1200 tokens) are passed to the LLM for broader context.
3. **Hybrid Retrieval**:
   - **Dense Search**: `intfloat/e5-large-v2` handles semantic meaning.
   - **Sparse Search**: `BM25` handles exact keyword matching.
   - Results are fused using Reciprocal Rank Fusion (RRF).
4. **Cross-Encoder Reranking**:
   - The fused chunks are scored and re-ordered by a strict `ms-marco-MiniLM-L-6-v2` cross-encoder to eliminate irrelevant context.
5. **Confidence Scoring & Generation**:
   - The system calculates a confidence score. If the score is high, the LLM generates a precise answer with inline citations (`[pX]`) mapped to exact source pages.
6. **Streaming Delivery**:
   - Tokens are streamed in real-time via SSE. Citations are extracted after generation completes and persisted alongside the conversation turn.

## 🛠️ Prerequisites

- [Git](https://git-scm.com/)
- [Node.js](https://nodejs.org/) (v18 or higher)
- [Python](https://www.python.org/) (v3.10 or higher)

## 📦 Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Powermind-Hackathon/ps2_daredevils.git
cd ps2_daredevils
```

### 2. Set Up the Backend
```bash
cd backend_khush

# Create and activate a virtual environment
python -m venv venv

# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Create a `.env` file inside `backend_khush/`:
```text
GROQ_API_KEY=your_groq_api_key_here
GEMINI_API_KEY=your_google_api_key_here  # Optional
```
*Get a free Groq API key from [console.groq.com](https://console.groq.com).*

### 4. Start the Backend Server
```bash
python main.py
```
*Runs on `http://127.0.0.1:8000`.*

### 5. Set Up and Start the Frontend
Open a **new terminal** (keep the backend running):
```bash
cd frontend
npm install
npm run dev
```
*Runs on `http://localhost:5173`. Open this URL in your browser.*

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/chat` | Send a message (non-streaming) |
| `POST` | `/chat/stream` | Send a message (SSE streaming) |
| `POST` | `/upload` | Upload one or more PDF files |
| `GET` | `/upload/list` | List all uploaded documents |
| `DELETE` | `/upload/{filename}` | Remove a document and re-index |
| `GET` | `/sessions` | List all saved chat sessions |
| `GET` | `/sessions/{id}` | Retrieve full conversation history |
| `DELETE` | `/sessions/{id}` | Delete a chat session |
| `GET` | `/models` | List available LLM models |
| `GET` | `/health` | System health check |

## ⚙️ Configuration
Advanced RAG parameters (chunk sizes, confidence thresholds, embedding models) can be modified in `backend_khush/config/config.yaml`.

## 📁 Project Structure
```
PowerMind/
├── README.md
├── backend_khush/
│   ├── main.py              # FastAPI entry point
│   ├── api/
│   │   ├── server.py         # App lifecycle & CORS
│   │   ├── routes.py         # All API endpoints
│   │   └── schemas.py        # Pydantic models
│   ├── pipeline/
│   │   └── rag_pipeline.py   # Core RAG orchestrator (query + stream)
│   ├── llm/
│   │   ├── groq_client.py    # Groq API client (sync + stream)
│   │   └── answer_formatter.py
│   ├── memory/
│   │   └── conversation.py   # Session persistence (JSON)
│   ├── embedding/            # E5-large-v2 embedder
│   ├── retrieval/            # FAISS + BM25 hybrid search
│   ├── chunking/             # Parent-child chunking
│   ├── reranking/            # Cross-encoder reranker
│   ├── confidence/           # Multi-signal confidence scorer
│   ├── ingestion/            # PDF parsing & OCR
│   ├── config/               # YAML configuration
│   └── requirements.txt
└── frontend/
    ├── index.html
    ├── package.json
    └── src/
        ├── App.jsx            # State management & streaming
        ├── index.css          # Full design system
        └── components/
            ├── Navbar.jsx
            ├── Sidebar.jsx    # Chat history & upload zone
            └── ChatInterface.jsx  # Messages, citations & input
```
