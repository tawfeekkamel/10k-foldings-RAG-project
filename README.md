# Financial 10-K RAG Explorer

A Retrieval-Augmented Generation system for question answering over SEC 10-K filings
(Apple, Microsoft, JPMorgan Chase, Bank of America — FY2025).

## Highlights
- **4 annual reports (~22 MB of PDF)** parsed with Docling into Markdown, indexed into **7,400+ chunks**
- **Structure-aware chunking**: tracks header hierarchy, slices tables into 5-row chunks with headers preserved, keeps code blocks intact
- **Hybrid retrieval**: Chroma vector search (NVIDIA `llama-nemotron-embed-1b-v2`) + BM25, fused with **Reciprocal Rank Fusion (k=60)**
- **Neural reranking** with NVIDIA `llama-nemotron-rerank-vl-1b-v2` (top-20 → top-5), retry with exponential backoff and RRF fallback
- **Grounded generation** with `meta/llama-3.3-70b-instruct`, streamed responses, refuses when context lacks the answer
- **FastAPI** backend (`/index`, `/retrieve`, `/retrieve_hybrid`, `/chat`) + **Streamlit** UI with latency tracking
- **30-question evaluation set** across 6 categories: single-fact, numerical, analytical, multi-section, comparative, adversarial

## Setup
```bash
python -m venv .venv && .venv\Scripts\activate
pip install fastapi uvicorn streamlit docling langchain-nvidia-ai-endpoints langchain-community chromadb rank_bm25 tenacity pandas requests
set NVIDIA_API_KEY=nvapi-...
python server.py        # API on http://127.0.0.1:8000
streamlit run app.py    # UI
```
