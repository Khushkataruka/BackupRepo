# PowerMind: Document Intelligence Platform
## Architecture & Pipeline Flow

This document provides a comprehensive overview of the PowerMind RAG (Retrieval-Augmented Generation) pipeline. It details the end-to-end data flow from PDF ingestion to the final Web UI response, highlighting the advanced mechanisms used to prevent hallucinations and ensure high-fidelity answers.

---

## 🏗️ System Architecture

```mermaid
graph TD
    subgraph Ingestion Pipeline
        A[PDF Documents] --> B(PyMuPDF / LlamaParse)
        B --> C[Text Extraction]
        B --> D[Full-Page Snapshots]
        C --> E[Smart Two-Tier Chunker]
        E --> F[Child Chunks ~300 tokens]
        E --> G[Parent Chunks ~1200 tokens]
        F --> H(Embedder: all-MiniLM-L6-v2)
        H --> I[(FAISS Dense Index)]
        F --> J[(BM25 Sparse Index)]
    end

    subgraph Query Pipeline
        U[User Query] --> Q1[Query Rewriter]
        Q1 --> R1(Hybrid Retrieval: RRF)
        I --> R1
        J --> R1
        R1 --> R2(Cross-Encoder Reranker)
        R2 --> S1(Confidence Scorer)
        R2 --> P1(Parent Context Expansion)
        G --> P1
    end

    subgraph Generation & Verification
        P1 --> LLM(Groq LLM: Llama-3)
        S1 --> LLM
        LLM --> |Generates Chain of Thought| LLM
        LLM --> V1(NLI Verifier: BART-MNLI)
        V1 --> |Contradiction Check| V1
    end

    subgraph Web Dashboard UI
        V1 --> UI[FastAPI Frontend]
        D -.-> |Hover Previews| UI
        UI --> C1[Trust Dashboard]
        UI --> C2[Interactive Citations]
        UI --> C3[Chain of Thought Accordion]
    end
```

---

## 🔄 Step-by-Step Execution Flow

### Phase 1: Ingestion & Indexing (`python cli.py ingest`)
1. **Document Processing**: `PyMuPDF` parses the uploaded PDFs. It extracts the raw text while simultaneously capturing a lightweight "snapshot" image of every single page. These snapshots are saved to the frontend folder for later UI rendering.
2. **Two-Tier Chunking**: The `SmartChunker` splits the document into two parallel structures:
   - **Child Chunks**: Small (~300 tokens) chunks optimized for highly accurate mathematical retrieval.
   - **Parent Chunks**: Larger (~1200 tokens) contextual blocks. Every child chunk maps back to a specific parent chunk.
3. **Dual Indexing**: 
   - **Dense Index**: Child chunks are embedded using the blazing-fast `all-MiniLM-L6-v2` model and stored in a FAISS vector database.
   - **Sparse Index**: Child chunks are tokenized and stored in a BM25 index for exact-keyword matching.

### Phase 2: Retrieval & Reranking
1. **Query Rewriting**: When a user asks a question, the `QueryRewriter` uses the conversation history (stored in memory) to resolve pronouns and context, generating a standalone search query.
2. **Hybrid Search**: The system queries both the FAISS index (semantic meaning) and the BM25 index (keyword match), merging the results using **Reciprocal Rank Fusion (RRF)** to get the best of both worlds.
3. **Cross-Encoder Reranking**: The top hybrid results are passed through an `ms-marco` Cross-Encoder model. This model scores the semantic relationship between the query and the chunk text with extreme precision, re-sorting the list.

### Phase 3: Context Expansion & Confidence Scoring
1. **Parent Context Expansion**: The system takes the top reranked *child chunks* and retrieves their corresponding *parent chunks*. This ensures the LLM sees the broader paragraph/section rather than an isolated sentence.
2. **Dynamic Confidence Scoring**: The `ConfidenceScorer` evaluates the mathematical scores from the Dense, Sparse, and Reranker models to assign a strict 3-level confidence label (**HIGH**, **MEDIUM**, or **LOW**).
   - If confidence is LOW, the system safely refuses to answer instead of hallucinating.

### Phase 4: Generation & Strict Verification
1. **Chain of Thought Reasoning**: The Groq LLM (e.g., Llama-3-70b) is prompted to think step-by-step inside a `<think>` block before drafting the final answer. It is strictly instructed to cite its sources using `[pX]` markers tied to the page numbers in the parent context.
2. **NLI Grounding Guard**: Before the answer is sent to the user, the `NLIVerifier` (`bart-large-mnli`) breaks the LLM's response into individual claims. It mathematically checks if the claims logically entail (match) or contradict the retrieved parent context.
   - **Hallucination Prevention**: If a contradiction is detected, the pipeline automatically downgrades the confidence to MEDIUM and issues a warning, guaranteeing strict groundedness.

### Phase 5: Web UI Dashboard Rendering
1. **Trust Dashboard**: The FastAPI backend serves the response to a vanilla JavaScript frontend. The UI updates the right-hand panel with real-time confidence scores, NLI verification status, and exact evidence snippets.
2. **Interactive UI Elements**:
   - **Reasoning Toggle**: The `<think>` block is parsed into a sleek, collapsible "Chain of Thought" accordion, allowing users to audit the AI's logic.
   - **Hover Citations**: The `[pX]` text citations are transformed into interactive tooltips. When a user hovers their mouse over a citation, the system fetches the full-page PDF snapshot created during Phase 1, allowing instant visual verification of the source document without leaving the chat.
