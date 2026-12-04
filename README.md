# Financial 10-K RAG Explorer

A Retrieval-Augmented Generation system for question answering over SEC 10-K filings
(Apple, Microsoft, JPMorgan Chase, Bank of America — FY2025).

## Highlights
- **4 annual reports (~22 MB of PDF)** parsed with Docling into Markdown, indexed into **7,400+ chunks**
- **Structure-aware chunking**: tracks header hierarchy, slices tables into 5-row chunks with headers preserved, keeps code blocks intact
- **Hybrid retrieval**: Chroma vector search (NVIDIA `llama-nemotron-embed-1b-v2`) + BM25, fused with **Reciprocal Rank Fusion (k=60)**
- **Neural reranking** with cross-encoder / NVIDIA reranker (top-20 → top-5), retry with exponential backoff and RRF fallback
- **Grounded agentic generation** with streaming responses, refusing when context lacks the answer
- **FastAPI** backend (`/index`, `/retrieve`, `/retrieve_hybrid`, `/chat`) + **React/Vite** web frontend & optional **Streamlit** UI
- **30-question evaluation suite** across 6 categories: single-fact, numerical, analytical, multi-section, comparative, adversarial

## Project Structure
```text
.
├── backend/              # Core RAG pipeline, FastAPI server & backend Dockerfile
├── frontend/             # React + Vite web UI & Nginx Dockerfile
├── streamlit_app/        # Optional Streamlit UI
├── evaluation/           # Evaluation runner, LLM-as-a-judge scorer, dataset & results
├── notebooks/            # Exploratory Jupyter notebooks
├── docker-compose.yml    # Full-stack Docker Compose setup (API + React frontend)
└── requirements.txt      # Python dependencies
```

## Setup

### Local Development
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements.txt

# Start the FastAPI backend (http://127.0.0.1:8000)
uvicorn backend.server:app --reload

# Option A: Start the React frontend (http://localhost:5173)
cd frontend && npm install && npm run dev

# Option B: Start the Streamlit UI
streamlit run streamlit_app/app.py
```

### Docker Compose
```bash
docker compose up --build
```

### Evaluation
```bash
python -m evaluation.evaluate
python -m evaluation.score_evaluation
```
