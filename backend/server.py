import os
import re
import time
import uuid
import shutil
import threading
import logging
import json
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Optional

import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from tenacity import retry, stop_after_attempt, wait_exponential

from backend.rag_pipeline import (
    docling_load_documents,
    chunk_markdown_advanced,
    initialize_embeddings,
    create_vector_store,
    get_vector_store,
    retrieve_hybrid_search,
    extract_text_content,
    extract_thinking_content,
    NVIDIA_API_KEY,
)
from backend.chat_store import (
    init_db,
    list_conversations,
    create_conversation,
    get_conversation,
    rename_conversation,
    delete_conversation,
    add_message,
)

# Structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("rag_server")

# Optional API key auth (active only when APP_API_KEY is set in environment)
APP_API_KEY = os.getenv("APP_API_KEY", "").strip()


def verify_api_key(x_api_key: Optional[str] = Header(default=None)):
    """Enforces X-API-Key header when APP_API_KEY is configured."""
    if APP_API_KEY and x_api_key != APP_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")


# Path sanitization helper
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9 _.\-()]+$")


def _sanitize_segment(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned or ".." in cleaned or "/" in cleaned or "\\" in cleaned:
        raise HTTPException(status_code=400, detail=f"Invalid {field_name}: '{value}'.")
    if not _SAFE_NAME_RE.match(cleaned):
        raise HTTPException(status_code=400, detail=f"Unsupported characters in {field_name}: '{value}'.")
    return cleaned


@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)
def invoke_llm_with_retry(model, msgs):
    """Invokes LLM with exponential backoff retry to handle transient 503 / 429 errors."""
    return model.invoke(msgs)


@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)
def stream_llm_with_retry(model, msgs):
    """Streams LLM output with exponential backoff retry."""
    chunks = []
    for chunk in model.stream(msgs):
        text = extract_text_content(chunk.content)
        if text:
            chunks.append(text)
    return chunks


app = FastAPI(title="Financial 10-K RAG API", version="1.0.0")
init_db()

# CORS middleware
_cors_env = os.getenv("CORS_ORIGINS", "*").strip()
_allowed_origins = ["*"] if _cors_env == "*" else [o.strip() for o in _cors_env.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory background ingestion job registry
ingestion_jobs: Dict[str, Dict] = {}
_jobs_lock = threading.Lock()


# Pydantic Schemas
class RetrieveRequest(BaseModel):
    query: str
    k: int = 5


class RetrieveHybridRequest(BaseModel):
    query: str
    k_semantic: int = 25
    k_bm25: int = 25
    top_n: int = 5
    rrf_k: int = 60
    use_rerank: bool = True
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    company: str = ""
    expand_neighbors: int = 1


class ChatRequest(BaseModel):
    query: str
    context: str = ""
    k_semantic: int = 25
    k_bm25: int = 25
    top_n: int = 5
    rrf_k: int = 60
    use_rerank: bool = True
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    expand_neighbors: int = 1
    llm_provider: str = "Google"
    model_name: str = "gemma-4-26b-a4b-it"
    google_api_key: str = ""
    history: List[Dict[str, str]] = []
    conversation_id: Optional[str] = None


class CreateConversationRequest(BaseModel):
    title: str = "New Chat"


class RenameConversationRequest(BaseModel):
    title: str


def _run_ingestion_job(job_id: str, file_path: str, sector: str, company: str, year: int, filename: str):
    """Background worker for Docling parsing, chunking, and Chroma indexing."""
    start = time.perf_counter()
    with _jobs_lock:
        ingestion_jobs[job_id]["status"] = "processing"
    try:
        logger.info("Job %s started: %s (%s / %s)", job_id, filename, sector, company)
        md_text = docling_load_documents(file_path)
        metadata = {
            "company": company,
            "ticker": company[:4].upper(),
            "sector": sector,
            "document_type": "10-K",
            "year": year,
            "source_file": filename,
        }
        chunks = chunk_markdown_advanced(md_text, global_metadata=metadata)
        embeddings = initialize_embeddings()
        create_vector_store(chunks, embeddings)

        elapsed = round(time.perf_counter() - start, 2)
        with _jobs_lock:
            ingestion_jobs[job_id].update({
                "status": "completed",
                "chunks_created": len(chunks),
                "elapsed_s": elapsed,
            })
        logger.info("Job %s completed: %d chunks in %.2fs", job_id, len(chunks), elapsed)
    except Exception as e:
        elapsed = round(time.perf_counter() - start, 2)
        logger.exception("Job %s failed: %s", job_id, e)
        with _jobs_lock:
            ingestion_jobs[job_id].update({
                "status": "failed",
                "error": str(e),
                "elapsed_s": elapsed,
            })


# Endpoints
@app.get("/health")
def health_check():
    """Lightweight liveness check for Docker / load balancers."""
    return {"status": "ok", "version": app.version}


@app.get("/status", dependencies=[Depends(verify_api_key)])
def get_status():
    """Returns total indexed chunks, chunk counts per company, and sector-to-company mapping."""
    try:
        vs = get_vector_store()
        data = vs.get(include=["metadatas"])
        metadatas = data.get("metadatas", [])

        companies: Dict[str, int] = {}
        sectors: Dict[str, set] = {}
        for meta in metadatas:
            if not meta:
                continue
            comp = meta.get("company")
            sec = meta.get("sector")
            if comp:
                companies[comp] = companies.get(comp, 0) + 1
                if sec:
                    sectors.setdefault(sec, set()).add(comp)

        return {
            "total_chunks": len(metadatas),
            "companies": companies,
            "sectors": {k: sorted(v) for k, v in sorted(sectors.items())},
        }
    except Exception as e:
        logger.warning("Status lookup failed: %s", e)
        return {"total_chunks": 0, "companies": {}, "sectors": {}}


@app.post("/index", dependencies=[Depends(verify_api_key)])
async def index_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    sector: str = Form(...),
    company: str = Form(...),
    year: int = Form(...),
    force: bool = Form(False),
):
    """
    Safely saves an uploaded 10-K PDF, deduplicates against existing indexed filings,
    and queues Docling parsing + Chroma indexing in the background.
    """
    safe_sector = _sanitize_segment(sector, "sector")
    safe_company = _sanitize_segment(company, "company")
    raw_filename = os.path.basename(file.filename or "")
    safe_filename = _sanitize_segment(raw_filename, "filename")
    if not safe_filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # Deduplication check against Chroma metadata
    if not force:
        try:
            vs = get_vector_store()
            existing = vs.get(
                where={"$and": [{"company": safe_company}, {"source_file": safe_filename}]},
                include=[],
            )
            if existing and existing.get("ids"):
                return {
                    "status": "duplicate",
                    "job_id": None,
                    "message": (
                        f"{safe_filename} for {safe_company} is already indexed "
                        f"({len(existing['ids'])} chunks). Pass force=true to re-index."
                    ),
                }
        except Exception as e:
            logger.warning("Deduplication check skipped: %s", e)

    data_root = os.path.abspath("data")
    target_dir = os.path.abspath(os.path.join(data_root, safe_sector, safe_company))
    if not target_dir.startswith(data_root + os.sep):
        raise HTTPException(status_code=400, detail="Resolved upload path escapes data directory.")

    os.makedirs(target_dir, exist_ok=True)
    file_path = os.path.join(target_dir, safe_filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    job_id = str(uuid.uuid4())
    with _jobs_lock:
        ingestion_jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "sector": safe_sector,
            "company": safe_company,
            "year": year,
            "filename": safe_filename,
            "chunks_created": 0,
            "error": None,
            "elapsed_s": 0.0,
        }

    background_tasks.add_task(
        _run_ingestion_job, job_id, file_path, safe_sector, safe_company, year, safe_filename
    )

    return {
        "status": "queued",
        "job_id": job_id,
        "message": f"Queued ingestion of {safe_filename} for {safe_company} ({safe_sector}).",
    }


@app.get("/jobs/{job_id}", dependencies=[Depends(verify_api_key)])
def get_job_status(job_id: str):
    """Returns the status of a background ingestion job."""
    with _jobs_lock:
        job = ingestion_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


@app.post("/retrieve", dependencies=[Depends(verify_api_key)])
def retrieve_vectors(req: RetrieveRequest):
    """Pure vector similarity retrieval."""
    try:
        vs = get_vector_store()
        results = vs.similarity_search_with_score(req.query, k=req.k)
        return {
            "results": [
                {"content": doc.page_content, "metadata": doc.metadata, "score": float(score)}
                for doc, score in results
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/retrieve_hybrid", dependencies=[Depends(verify_api_key)])
def retrieve_hybrid(req: RetrieveHybridRequest):
    """Hybrid search combining Chroma vector + cached BM25, RRF, reranking, and neighbor expansion."""
    try:
        results = retrieve_hybrid_search(
            query=req.query,
            k_semantic=req.k_semantic,
            k_bm25=req.k_bm25,
            top_n=req.top_n,
            rrf_k=req.rrf_k,
            use_rerank=req.use_rerank,
            rerank_model=req.rerank_model,
            company=req.company or None,
            expand_neighbors=req.expand_neighbors,
        )
        return {
            "results": [
                {"content": doc.page_content, "metadata": doc.metadata, "score": float(score)}
                for doc, score in results
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/conversations", dependencies=[Depends(verify_api_key)])
def api_list_conversations():
    """Returns all saved conversations ordered by most recently updated."""
    return {"conversations": list_conversations()}


@app.post("/conversations", dependencies=[Depends(verify_api_key)])
def api_create_conversation(req: CreateConversationRequest):
    """Creates a new empty conversation."""
    return create_conversation(title=req.title)


@app.get("/conversations/{conversation_id}", dependencies=[Depends(verify_api_key)])
def api_get_conversation(conversation_id: str):
    """Returns a single conversation along with all of its messages."""
    conv = get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail=f"Conversation '{conversation_id}' not found.")
    return conv


@app.patch("/conversations/{conversation_id}", dependencies=[Depends(verify_api_key)])
def api_rename_conversation(conversation_id: str, req: RenameConversationRequest):
    """Renames an existing conversation."""
    clean_title = req.title.strip()
    if not clean_title:
        raise HTTPException(status_code=400, detail="Conversation title cannot be empty.")
    updated = rename_conversation(conversation_id, clean_title)
    if not updated:
        raise HTTPException(status_code=404, detail=f"Conversation '{conversation_id}' not found.")
    return updated


@app.delete("/conversations/{conversation_id}", dependencies=[Depends(verify_api_key)])
def api_delete_conversation(conversation_id: str):
    """Deletes a conversation and all its messages."""
    deleted = delete_conversation(conversation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Conversation '{conversation_id}' not found.")
    return {"status": "deleted", "id": conversation_id}


@app.post("/chat", dependencies=[Depends(verify_api_key)])
def chat_with_llm(req: ChatRequest):
    """
    Agentic chat endpoint where the LLM can call `search_financial_filings(query, company)`
    multiple times, streaming tool progress, final Markdown answer, and trailing `__METADATA__`.
    """
    try:
        conv_id = (req.conversation_id or "").strip() or None
        if conv_id:
            add_message(conv_id, "user", req.query)

        def token_generator():
            req_start = time.perf_counter()
            retrieve_elapsed = 0.0

            if req.llm_provider.lower() == "google":
                from langchain_google_genai import ChatGoogleGenerativeAI
                g_key = req.google_api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
                if not g_key:
                    err_msg = "Google API Key is not configured. Please enter your API key in RAG Configuration."
                    if conv_id:
                        add_message(conv_id, "assistant", "", error=err_msg)
                    yield f"❌ *[Error: {err_msg}]*\n"
                    return
                llm = ChatGoogleGenerativeAI(
                    model=req.model_name or "gemma-4-26b-a4b-it",
                    google_api_key=g_key,
                    temperature=0.0,
                )
            else:
                llm = ChatNVIDIA(
                    model=req.model_name or "nvidia/nemotron-3.5-lightning-30b-a3b",
                    nvidia_api_key=NVIDIA_API_KEY,
                    max_tokens=4096,
                    timeout=180,
                )

            all_sources = []
            tool_call_log = []
            sources_lock = threading.Lock()
            captured_thinking_parts: List[str] = []
            captured_answer_parts: List[str] = []
            recorded_steps: List[Dict] = []

            @tool
            def search_financial_filings(query: str, company: str = "") -> str:
                """
                Search the indexed FY2025 10-K filings for relevant passages.
                Optional `company` filter: one of 'Apple', 'Microsoft', 'JPMorgan Chase', 'Bank of America', or '' for all.
                For comparative questions involving multiple companies, call this tool separately for each company.
                """
                nonlocal retrieve_elapsed
                t0 = time.perf_counter()
                results = retrieve_hybrid_search(
                    query=query,
                    k_semantic=req.k_semantic,
                    k_bm25=req.k_bm25,
                    top_n=req.top_n,
                    rrf_k=req.rrf_k,
                    use_rerank=req.use_rerank,
                    rerank_model=req.rerank_model,
                    company=company or None,
                    expand_neighbors=req.expand_neighbors,
                )
                elapsed = time.perf_counter() - t0
                formatted_docs = []
                local_sources = []
                for doc, score in results:
                    comp = doc.metadata.get("company", "Unknown")
                    year = doc.metadata.get("year", "Unknown")
                    section = doc.metadata.get("context", "Unknown")
                    formatted_docs.append(
                        f"[Source: Company={comp}, Year={year}, Section={section}]\nContent: {doc.page_content}"
                    )
                    local_sources.append({
                        "company": comp,
                        "year": year,
                        "context": section,
                        "content": doc.page_content,
                    })
                with sources_lock:
                    retrieve_elapsed += elapsed
                    tool_call_log.append({"query": query, "company": company})
                    all_sources.extend(local_sources)
                return "\n\n---\n\n".join(formatted_docs) if formatted_docs else "No relevant documents found."

            tools_map = {search_financial_filings.name: search_financial_filings}
            llm_with_tools = llm.bind_tools([search_financial_filings])

            messages = [
                SystemMessage(content=(
                    "You are a helpful financial analyst assistant.\n"
                    "You have access to `search_financial_filings(query, company)` covering FY2025 10-K filings for "
                    "Apple, Microsoft, JPMorgan Chase, and Bank of America.\n"
                    "Always pass `company` when the question refers to a specific company.\n"
                    "If you need to compare multiple companies or cover distinct topics, call the search tool separately for each.\n"
                    "Use concise search queries (avoid filler like 'Form 10-K' that matches boilerplate certifications).\n"
                    "Only answer based on the search results. If the information is not present, clearly state that you don't know."
                ))
            ]

            if req.history:
                for msg in req.history:
                    role = msg.get("role")
                    content = msg.get("content", "")
                    if role == "user":
                        messages.append(HumanMessage(content=content))
                    elif role == "assistant":
                        messages.append(AIMessage(content=content))
                    elif role == "system":
                        messages.append(SystemMessage(content=content))

            messages.append(HumanMessage(content=req.query))

            def _stream_turn(model_obj, turn_messages):
                """Streams a single LLM turn, yielding thinking events and text tokens live."""
                agg = None
                turn_text_len = 0
                for chunk in model_obj.stream(turn_messages):
                    agg = chunk if agg is None else (agg + chunk)
                    think_delta = extract_thinking_content(chunk)
                    if think_delta:
                        captured_thinking_parts.append(think_delta)
                        yield f"\n🧠 *[Thinking: {json.dumps(think_delta)}]*\n"
                    text_delta = extract_text_content(chunk.content)
                    if text_delta:
                        turn_text_len += len(text_delta)
                        captured_answer_parts.append(text_delta)
                        yield text_delta
                return agg, turn_text_len

            max_iterations = 5
            reached_max = True
            answer_emitted_chars = 0

            for _ in range(max_iterations):
                agg_response = None
                turn_chars = 0
                gen = _stream_turn(llm_with_tools, messages)
                try:
                    while True:
                        out = next(gen)
                        if not out.startswith("\n🧠 *[Thinking:"):
                            turn_chars += len(out)
                        yield out
                except StopIteration as stop:
                    agg_response, turn_chars = stop.value

                tool_calls = getattr(agg_response, "tool_calls", None) or []
                if tool_calls:
                    messages.append(agg_response)
                    batch_steps = []
                    for tc in tool_calls:
                        search_q = tc["args"].get("query", req.query)
                        search_c = tc["args"].get("company", "")
                        label = f"{search_q} ({search_c})" if search_c else search_q
                        step_entry: Dict = {
                            "id": f"step-{len(recorded_steps) + 1}",
                            "query": search_q,
                            "status": "searching",
                        }
                        if search_c:
                            step_entry["company"] = search_c
                        recorded_steps.append(step_entry)
                        batch_steps.append(step_entry)
                        yield f"\n🔍 *[LLM decided to search: '{label}']* \n"

                    def _exec_tc(tc):
                        t_name = tc["name"]
                        try:
                            if t_name in tools_map:
                                return tc["id"], tools_map[t_name].invoke(tc["args"]), None
                            return tc["id"], f"Error: Tool '{t_name}' is not recognized.", None
                        except Exception as exc:
                            return tc["id"], f"Search failed: {str(exc)}", str(exc)

                    if len(tool_calls) > 1:
                        with ThreadPoolExecutor(max_workers=min(4, len(tool_calls))) as pool:
                            tc_results = list(pool.map(_exec_tc, tool_calls))
                    else:
                        tc_results = [_exec_tc(tool_calls[0])]

                    for step_entry, (tc_id, tool_result, err) in zip(batch_steps, tc_results):
                        messages.append(ToolMessage(content=tool_result, tool_call_id=tc_id))
                        if err:
                            step_entry["status"] = "failed"
                            step_entry["detail"] = err
                            yield f"❌ *[Search failed: {err}]*\n\n"
                        else:
                            step_entry["status"] = "completed"
                            yield "✅ *[Search completed. Tool processed results]*\n\n"
                else:
                    reached_max = False
                    answer_emitted_chars += turn_chars
                    break

            if reached_max:
                recorded_steps.append({
                    "id": f"step-{len(recorded_steps) + 1}",
                    "query": "Agent reached maximum search iterations. Generating final answer",
                    "status": "warning",
                })
                yield "\n\n⚠️ *[Agent reached maximum search iterations. Generating final answer]*\n\n"
                messages.append(SystemMessage(content="You have reached the maximum iterations. Use your current context to answer the original query as best as possible."))
                gen = _stream_turn(llm, messages)
                try:
                    while True:
                        yield next(gen)
                except StopIteration as stop:
                    _, extra_chars = stop.value
                    answer_emitted_chars += extra_chars

            # Two-stage safe non-empty fallback when a reasoning model exhausts tokens or returns empty content
            if answer_emitted_chars == 0:
                logger.warning("Empty answer detected; running Stage 1 retry with gathered context...")
                retry_messages = list(messages) + [
                    SystemMessage(
                        content=(
                            "Your previous response produced no visible final answer. "
                            "Using all the financial filing context gathered above, write a clear, complete final answer now."
                        )
                    )
                ]
                gen = _stream_turn(llm, retry_messages)
                try:
                    while True:
                        yield next(gen)
                except StopIteration as stop:
                    _, stage1_chars = stop.value
                    answer_emitted_chars += stage1_chars

            if answer_emitted_chars == 0:
                logger.warning("Stage 1 retry still empty; running Stage 2 concise fallback...")
                captured_thinking = "".join(captured_thinking_parts)[-4000:]
                compact_ctx = "\n\n---\n\n".join(
                    f"[{s['company']} FY{s['year']} - {s['context']}]\n{s['content'][:700]}"
                    for s in all_sources[:12]
                )
                concise_messages = [
                    SystemMessage(content="Write only the final concise answer—no step-by-step reasoning."),
                    HumanMessage(
                        content=(
                            f"Question: {req.query}\n\n"
                            f"Prior reasoning notes:\n{captured_thinking or '(none)'}\n\n"
                            f"Retrieved 10-K context:\n{compact_ctx or '(none)'}\n\n"
                            "Write only the final concise answer—no step-by-step reasoning."
                        )
                    ),
                ]
                for chunk in llm.stream(concise_messages):
                    text_delta = extract_text_content(chunk.content)
                    if text_delta:
                        answer_emitted_chars += len(text_delta)
                        captured_answer_parts.append(text_delta)
                        yield text_delta

            if answer_emitted_chars == 0 and captured_thinking_parts:
                fallback_text = "".join(captured_thinking_parts).strip()
                captured_answer_parts.append(fallback_text)
                yield fallback_text

            total_elapsed = round(time.perf_counter() - req_start, 3)
            logger.info(
                "Chat completed | provider=%s model=%s tools=%d sources=%d retrieve=%.2fs total=%.2fs",
                req.llm_provider, req.model_name, len(tool_call_log), len(all_sources), retrieve_elapsed, total_elapsed,
            )

            metadata_payload = {
                "sources": all_sources,
                "tool_calls": tool_call_log,
                "retrieve_s": round(retrieve_elapsed, 3),
                "total_s": total_elapsed,
            }

            if conv_id:
                try:
                    add_message(
                        conv_id,
                        "assistant",
                        "".join(captured_answer_parts).lstrip(),
                        thinking="".join(captured_thinking_parts).strip() or None,
                        steps=recorded_steps or None,
                        metadata=metadata_payload,
                    )
                except Exception as persist_err:
                    logger.exception("Failed to persist assistant message for conversation %s: %s", conv_id, persist_err)

            yield "\n\n__METADATA__\n"
            yield json.dumps(metadata_payload)

        return StreamingResponse(token_generator(), media_type="text/plain")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Optional local interactive CLI (never runs when imported by Uvicorn/Gunicorn)
api_server = None
api_thread = None


def start_server():
    global api_server, api_thread
    if api_server is not None:
        print("API Server is already running.")
        return

    config = uvicorn.Config(app, host="127.0.0.1", port=8000, log_level="info")
    api_server = uvicorn.Server(config)
    api_thread = threading.Thread(target=api_server.run, daemon=True)
    api_thread.start()
    print("FastAPI server started in a background thread at http://127.0.0.1:8000")


def stop_server():
    global api_server, api_thread
    if api_server is not None:
        api_server.should_exit = True
        api_thread.join(timeout=5)
        api_server = None
        api_thread = None
        print("FastAPI server thread terminated.")
    else:
        print("No API Server process/thread is currently running.")


def cli_interaction():
    while True:
        command = input("Enter command (start/stop/exit): ").strip().lower()
        if command == "start":
            start_server()
        elif command == "stop":
            stop_server()
        elif command == "exit":
            stop_server()
            print("Exiting CLI.")
            break
        else:
            print("Unknown command. Please enter 'start', 'stop', or 'exit'.")


if __name__ == "__main__":
    cli_interaction()
