# Folio — Financial 10-K Agentic RAG

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.138-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangChain](https://shields.io)](https://langchain.com)
[![React 19](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.8-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-FF6F00)](https://www.trychroma.com/)
[![SQLite](https://img.shields.io/badge/SQLite-Chat%20History-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://docs.docker.com/compose/)

An end-to-end **Agentic Retrieval-Augmented Generation (RAG)** system for deep financial analysis over SEC Form 10-K annual filings (**Apple, Microsoft, JPMorgan Chase, and Bank of America — FY2025**).

Built with structure-aware PDF parsing (**Docling**), hybrid **Chroma + BM25** retrieval fused via **Reciprocal Rank Fusion (RRF)**, neural cross-encoder reranking, multi-step tool-calling generation, **SQLite persistent chat history**, and a modern **React + Vite** workspace.

---

## Screenshots

### Workspace & Persistent Chat History
![Folio Home Workspace](docs/screenshots/home-light.png)

### Agentic 10-K Q&A with Thinking Trace & Citations
![Agentic 10-K Q&A](docs/screenshots/chat-qa-light.png)

### Dark Mode & Live RAG Configuration
![Dark Mode and RAG Configuration](docs/screenshots/dark-config.png)

---

## System Architecture

```mermaid
flowchart LR
    PDF["10-K PDF Filings"] --> Docling["Docling Parser<br/>(Markdown + Tables)"]
    Docling --> Chunker["Structure-Aware Chunker<br/>(Headers + 5-Row Table Slices)"]
    Chunker --> Chroma["ChromaDB Vector Store<br/>(llama-nemotron-embed-1b-v2)"]
    Chunker --> BM25["Cached BM25 Index"]

    User["React + Vite UI<br/>(Folio Workspace)"] <--> API["FastAPI Backend"]
    API <--> SQLite["SQLite Store<br/>(Persistent Chat History)"]
    API --> Agent["Agentic LLM<br/>(Google Gemma 4 / NVIDIA)"]
    Agent -->|search_financial_filings| Hybrid["Hybrid Retrieval<br/>Chroma + BM25 -> RRF (k=60)"]
    Chroma --> Hybrid
    BM25 --> Hybrid
    Hybrid --> Rerank["Neural Cross-Encoder Reranker<br/>+ Neighbor Chunk Expansion"]
    Rerank --> Agent
    Agent -->|Streaming SSE + Citations| User
```

---

## Key Features

- **Structure-Aware 10-K Ingestion**: Parses complex multi-hundred-page SEC filings (~22 MB total) with **Docling**, preserving section header hierarchies and slicing large financial tables into 5-row chunks with repeated headers.
- **Hybrid Search + RRF + Neural Reranking**: Combines dense vector retrieval (`nvidia/llama-nemotron-embed-1b-v2` in ChromaDB) with lexical **BM25**, fuses candidates with **Reciprocal Rank Fusion (`k=60`)**, reranks with a local Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) or NVIDIA Reranker, and expands adjacent neighbor chunks for complete context.
- **Agentic Multi-Query Reasoning**: The LLM dynamically invokes `search_financial_filings(query, company)`—splitting comparative questions into parallel per-company searches—and streams live reasoning steps, tool activity, and grounded Markdown answers with strict abstention when evidence is absent.
- **Persistent Chat History (SQLite)**: Full multi-conversation history stored in SQLite (`data/chat_history.db`, mounted across Docker rebuilds), preserving every message's answer, thinking trace, agent search steps, and source citations, with a collapsible History sidebar for switching, renaming, and deleting chats.
- **Interactive React Workspace**: Clean Light/Dark UI with a slide-over Knowledge Base & PDF upload drawer, real-time RAG/model configuration sliders, expandable source citations, and session latency telemetry.

---

## Indexed Corpus

| Company | Sector | Filing | Indexed Chunks |
| :--- | :--- | :--- | ---: |
| **JPMorgan Chase** | Banking | FY2025 Form 10-K | 3,512 |
| **Bank of America** | Banking | FY2025 Form 10-K | 2,171 |
| **Microsoft** | Tech | FY2025 Form 10-K | 1,098 |
| **Apple** | Tech | FY2025 Form 10-K | 617 |
| **Total** | **2 Sectors** | **4 Filings** | **7,398** |

---

## Evaluation Results

Evaluated on a curated **30-question benchmark** ([rag_evaluation_dataset.json](evaluation/rag_evaluation_dataset.json)) spanning 6 reasoning categories, scored automatically using a RAGAS-style **LLM-as-a-Judge** (`gemma-4-26b-a4b-it`, `temperature=0.0`) on a `0.00–1.00` scale. Full per-question outputs and judge rationales are available in [rag_evaluation_scored.csv](evaluation/rag_evaluation_scored.csv).

### Overall Summary

| Metric | Score | Notes |
| :--- | :---: | :--- |
| **Answer Relevancy** | **1.000** | 30 / 30 directly addressed the question |
| **Faithfulness** | **0.943** | 26 / 30 scored `1.00` (zero hallucinations) |
| **Correctness** | **0.883** | 24 / 30 exact semantic matches with ground truth |
| **Context Recall** | **0.836** | Measured across the 26 answerable questions |
| **Context Precision** | **0.770** | Weighted toward relevant chunks ranked first |

### Breakdown by Category

| Cat. | Category | Questions | Context Precision | Context Recall | Faithfulness | Answer Relevancy | Correctness | Avg Latency |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | Single-Fact | 6 | 0.700 | 0.833 | 1.000 | 1.000 | 0.833 | 59.3s |
| **B** | Numerical | 6 | 0.583 | 0.722 | 0.833 | 1.000 | 0.833 | 38.7s |
| **C** | Analytical | 6 | 0.867 | 0.928 | 0.975 | 1.000 | 0.967 | 46.4s |
| **D** | Multi-Section | 4 | 1.000 | 0.708 | 0.988 | 1.000 | 0.750 | 127.3s |
| **E** | Comparative | 4 | 0.780 | 1.000 | 0.875 | 1.000 | 0.925 | 123.2s |
| **F** | Adversarial *(Unanswerable)* | 4 | N/A | N/A | **1.000** | **1.000** | **1.000** | 37.9s |
| — | **Overall** | **30** | **0.770** | **0.836** | **0.943** | **1.000** | **0.883** | **67.3s** |

> **Hallucination Defense**: On Category F (Adversarial / unanswerable questions outside the FY2025 filings), the system achieved **1.000** across faithfulness, relevancy, and correctness—cleanly abstaining on all 4 prompts.

---

## Project Structure

```text
.
├── backend/
│   ├── server.py             # FastAPI endpoints (chat, retrieval, ingestion, conversations)
│   ├── rag_pipeline.py       # Docling parser, structure-aware chunker, hybrid RRF + reranker
│   ├── chat_store.py         # Thread-safe SQLite store for persistent chat history
│   └── Dockerfile            # CPU-optimized Python 3.11 API container
├── frontend/
│   ├── src/
│   │   ├── App.tsx           # Main workspace state & conversation lifecycle
│   │   ├── api/client.ts     # Streaming chat & conversation REST client
│   │   ├── components/       # ChatSidebar, Header, ChatMessageItem, SourcesDrawer, ConfigPanel, etc.
│   │   └── styles/           # Design tokens (light/dark) & global styles
│   └── Dockerfile            # Multi-stage Node 22 + Nginx production build
├── evaluation/
│   ├── evaluate.py           # End-to-end benchmark runner
│   ├── score_evaluation.py   # LLM-as-a-Judge RAGAS-style scorer
│   ├── rag_evaluation_dataset.json
│   └── rag_evaluation_scored.csv
├── docs/screenshots/         # UI screenshots for documentation
├── streamlit_app/            # Optional legacy Streamlit interface
├── notebooks/                # Exploratory RAG pipeline notebook
├── docker-compose.yml        # Full-stack Docker Compose (API + React frontend)
├── .env.example              # Environment variable template
└── requirements.txt          # Pinned Python dependencies
```

---

## REST API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Liveness check returning service status and version |
| `GET` | `/status` | Indexed chunk totals, per-company counts, and sector map |
| `POST` | `/index` | Upload a 10-K PDF and queue background Docling + Chroma indexing |
| `GET` | `/jobs/{job_id}` | Poll background PDF ingestion job progress |
| `POST` | `/retrieve` | Pure Chroma vector similarity search |
| `POST` | `/retrieve_hybrid` | Hybrid Chroma + BM25 search with RRF, reranking, and neighbor expansion |
| `POST` | `/chat` | Streaming agentic chat with tool calls, thinking trace, citations, and auto-persistence |
| `GET` | `/conversations` | List all saved conversations (ordered by most recently updated) |
| `POST` | `/conversations` | Create a new conversation |
| `GET` | `/conversations/{id}` | Load a conversation and all persisted messages |
| `PATCH` | `/conversations/{id}` | Rename a conversation |
| `DELETE` | `/conversations/{id}` | Delete a conversation and cascade-delete its messages |

---

## Quickstart

### 1. Configure Environment Variables
```bash
cp .env.example .env
# Edit .env and add your NVIDIA_API_KEY and GEMINI_API_KEY
```

### 2. Run with Docker Compose (Recommended)
```bash
docker compose up -d --build
```
- **Frontend UI**: http://localhost:5173
- **Backend API & Swagger Docs**: http://localhost:8000/docs
- **Persistent Data**: `./chroma_db_nv_e5` (vector store) and `./data/chat_history.db` (SQLite chat history) are mounted on the host so data survives container rebuilds.

### 3. Local Development (Without Docker)
```bash
# Backend
python -m venv .venv
.venv\Scripts\activate              # Windows (or: source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
uvicorn backend.server:app --reload

# Frontend (in a second terminal)
cd frontend
npm install
npm run dev
```

### 4. Run the Evaluation Suite
```bash
python -m evaluation.evaluate
python -m evaluation.score_evaluation
```
