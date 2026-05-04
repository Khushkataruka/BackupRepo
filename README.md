# PowerMind — Enterprise Knowledge RAG

PowerMind is a state-of-the-art, multi-user Retrieval-Augmented Generation (RAG) web application built specifically for highly accurate analysis of complex financial reports, PDFs, and documents.

This project was evolved from a basic prototype into a secure, full-stack, production-ready system featuring multi-user isolation, advanced layout-aware PDF extraction, dynamic evidence highlighting, and real-time LLM streaming.

---

## 🏗️ Technical Stack & Architecture

### 1. Frontend Architecture
* **Stack:** React, Vite, Vanilla CSS
* **Design System:** Custom Glassmorphism UI, Responsive CSS Flexbox/Grid
* **Key Components:**
  * **AuthPage:** Secure JWT-based login and registration interface.
  * **ChatInterface:** Real-time conversational UI supporting Server-Sent Events (SSE) for streaming text. Includes a dynamically split viewer to view PDFs side-by-side with chat.
  * **Evidence Viewer:** Renders top-5 retrieved context chunks and allows users to click citations to instantly view the exact source page with red bounding-box highlights.

### 2. Backend API & Security
* **Stack:** FastAPI, Uvicorn, Python 3.13
* **Security Layer:** 
  * `python-jose` for JWT generation and verification.
  * `bcrypt` for secure, salted password hashing.
  * Dependency Injection for route-level authentication.
* **Database:** `SQLAlchemy` with `SQLite` (`powermind.db`). Manages User profiles, Chat Sessions, Chat Turns (history), and Document Metadata.
* **Multi-User Isolation:** Each user's uploaded documents and vector indexes are strictly segregated in isolated directories on disk to ensure absolute data privacy.

### 3. Advanced Document Ingestion (The Pipeline)
* **Text & Table Extraction:** `pdfplumber`
  * Upgraded from PyMuPDF to explicitly use `pdfplumber`'s layout-aware parsing. This prevents complex financial tables and multi-column pages from being "flattened", preserving grid layouts so the LLM can read data accurately.
* **Scanned Document Fallback:** `EasyOCR` + `PyMuPDF` (fitz)
  * PyMuPDF handles page rasterization, while a localized PyTorch EasyOCR model kicks in if a page is entirely image-based.
* **Document Lifecycle:** Automated 30-day expiry cleanup task running on the server.

### 4. Hybrid Retrieval & Reranking
* **Dense Search:** `FAISS` with HuggingFace embeddings (`all-MiniLM-L6-v2`) for semantic similarity.
* **Sparse Search:** `BM25` for exact-keyword matching (crucial for financial metrics and specific names).
* **Reranker:** Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) to intelligently sort and combine sparse/dense results.
* **Context Expansion:** Dynamically retrieves "parent" chunks surrounding the highly-ranked "child" snippets to ensure the LLM never lacks context.

### 5. LLM Generation & Formatting
* **Provider:** `Groq` API
* **Models:** Native integration with `Llama 3.3 70B`, `Llama 3.1 8B`, and `Gemma 2 9B`.
* **Dynamic Generation:** Calculates optimal `max_tokens` dynamically based on the length of the retrieved context.
* **Answer Formatter:** Enforces a rigid structure where the LLM must provide inline citations (e.g., `[p4]`), refuses to hallucinate ("Not found in the document"), and securely extracts a **✨ Final Short Answer** summary for the UI.

---

## 🚀 Key Milestones & Fixes Achieved

1. **Multi-User Migration:** Migrated the app from a global state to a secure `JWT` authentication system. The RAG pipeline was refactored to lazily initialize per-user instances on the fly.
2. **Visual Evidence Highlighting:** Implemented a system where PyMuPDF draws solid red bounding-boxes over exact images and charts on the server, returning a rendered PNG for the frontend to display beside the chat.
3. **Streaming State Fixes:** Resolved complex bugs regarding Server-Sent Events (SSE), ensuring that the final, accumulated stream chunks were properly captured and written to the SQLite database so historical chats remain visible.
4. **Layout-Aware PDF Reading:** Addressed the inability to read financial tables by replacing the text-extraction engine with `pdfplumber`, securing state-of-the-art accuracy on Adani's complex financial reports.
