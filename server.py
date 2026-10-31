import os
import shutil
import threading
import uvicorn
import json
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Dict

# Import LangChain Messages & Tools
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from tenacity import retry, stop_after_attempt, wait_exponential

# Import our backend RAG functions
from backend import (
    docling_load_documents,
    chunk_markdown_advanced,
    initialize_embeddings,
    create_vector_store,
    get_vector_store,
    query_llm_with_context,
    retrieve_hybrid_search
)

@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True
)
def invoke_llm_with_retry(model, msgs):
    """Invokes LLM with exponential backoff retry to handle transient 503 / 429 errors."""
    return model.invoke(msgs)

@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True
)
def stream_llm_with_retry(model, msgs):
    """Streams LLM output with exponential backoff retry."""
    return [chunk.content for chunk in model.stream(msgs)]

app = FastAPI(title="RAG Financial API Server")

# Pydantic Schemas
class RetrieveRequest(BaseModel):
    query: str
    k: int = 5

class RetrieveHybridRequest(BaseModel):
    query: str
    k_semantic: int = 10
    k_bm25: int = 10
    top_n: int = 5
    rrf_k: int = 60
    use_rerank: bool = True
    rerank_model: str = "nvidia/llama-nemotron-rerank-vl-1b-v2"

class ChatRequest(BaseModel):
    query: str
    context: str = ""
    k_semantic: int = 10
    k_bm25: int = 10
    top_n: int = 5
    rrf_k: int = 60
    use_rerank: bool = True
    rerank_model: str = "nvidia/llama-nemotron-rerank-vl-1b-v2"
    llm_provider: str = "NVIDIA"
    model_name: str = "meta/llama-3.3-70b-instruct"
    google_api_key: str = ""
    history: List[Dict[str, str]] = []

# Endpoints
@app.get("/status")
def get_status():
    """
    1- Initialize the vector database + retrieve the chunks in it.
    Returns what companies are indexed and how many chunks each has.
    """
    try:
        vs = get_vector_store()
        data = vs.get(include=["metadatas"])
        metadatas = data.get("metadatas", [])
        
        # Count chunks per company
        companies = {}
        for meta in metadatas:
            if meta and "company" in meta:
                company = meta["company"]
                companies[company] = companies.get(company, 0) + 1
                
        return {
            "total_chunks": len(metadatas),
            "companies": companies
        }
    except Exception as e:
        return {
            "total_chunks": 0,
            "companies": {}
        }

@app.post("/index")
async def index_document(
    file: UploadFile = File(...),
    sector: str = Form(...),
    company: str = Form(...),
    year: int = Form(...)
):
    """
    2- Indexing new company and make the logic of creating new folder in it.
    Check first if it's already there or not.
    """
    try:
        sector = sector.strip()
        company = company.strip()
        if not sector or not company:
            raise HTTPException(status_code=400, detail="Sector and Company names cannot be empty.")

        data_dir = "data"
        target_dir = os.path.join(data_dir, sector, company)
        
        # Check if folder exists
        if not os.path.exists(target_dir):
            os.makedirs(target_dir)
            print(f"Created new directory: {target_dir}")
        else:
            print(f"Directory already exists: {target_dir}")
            
        file_path = os.path.join(target_dir, file.filename)
        
        # Save file
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Run pipeline
        md_text = docling_load_documents(file_path)
        metadata = {
            "company": company,
            "ticker": company[:4].upper(),
            "sector": sector,
            "document_type": "10-K",
            "year": year,
            "source_file": file.filename
        }
        chunks = chunk_markdown_advanced(md_text, global_metadata=metadata)
        
        embeddings = initialize_embeddings()
        create_vector_store(chunks, embeddings)
        
        return {
            "status": "success",
            "message": f"Successfully indexed {file.filename} for {company} under {sector}.",
            "chunks_created": len(chunks)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/retrieve")
def retrieve_vectors(req: RetrieveRequest):
    """
    4- Vector retrieval.
    Searches the database and returns the top-k matched chunks.
    """
    try:
        vs = get_vector_store()
        results = vs.similarity_search_with_score(req.query, k=req.k)
        
        serialized_results = []
        for doc, score in results:
            serialized_results.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": float(score)
            })
        return {"results": serialized_results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/retrieve_hybrid")
def retrieve_hybrid(req: RetrieveHybridRequest):
    """
    Hybrid search combining vector and BM25 search, merged via RRF and reranked.
    """
    try:
        results = retrieve_hybrid_search(
            query=req.query,
            k_semantic=req.k_semantic,
            k_bm25=req.k_bm25,
            top_n=req.top_n,
            rrf_k=req.rrf_k,
            use_rerank=req.use_rerank,
            rerank_model=req.rerank_model
        )
        
        serialized_results = []
        for doc, score in results:
            serialized_results.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": float(score)
            })
        return {"results": serialized_results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat")
def chat_with_llm(req: ChatRequest):
    """
    Exposes an Agentic chat loop where the LLM can query the database multiple times,
    rewriting queries to find accurate details, and streaming results.
    """
    try:
        def token_generator():
            from backend import NVIDIA_API_KEY
            
            # 1. Initialize LLM cleanly
            if req.llm_provider.lower() == "google":
                from langchain_google_genai import ChatGoogleGenerativeAI
                g_key = req.google_api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
                if not g_key:
                    yield "❌ *[Error: Google API Key is not configured. Please enter your API key in the RAG Configuration tab.]*\n"
                    return
                llm = ChatGoogleGenerativeAI(
                    model=req.model_name or "gemini-2.5-flash",
                    google_api_key=g_key,
                    temperature=0.0
                )
            else:
                # Pass API key explicitly to avoid mutating shared os.environ
                llm = ChatNVIDIA(
                    model=req.model_name or "meta/llama-3.3-70b-instruct", 
                    nvidia_api_key=NVIDIA_API_KEY,
                    timeout=180
                )
            
            # Shared storage for structured metadata tracking
            all_sources = []

            # 2. Define the tool cleanly (it will update all_sources dynamically)
            @tool
            def search_financial_filings(query: str) -> str:
                """
                Search the indexed financial documents (10-K filings) for relevant passages.
                Use this tool to find financial metrics, profit, revenue, balance sheets, risks, etc.
                You can query multiple times for different companies or years.
                """
                results = retrieve_hybrid_search(
                    query=query,
                    k_semantic=req.k_semantic,
                    k_bm25=req.k_bm25,
                    top_n=req.top_n,
                    rrf_k=req.rrf_k,
                    use_rerank=req.use_rerank,
                    rerank_model=req.rerank_model
                )
                formatted_docs = []
                for doc, score in results:
                    company = doc.metadata.get("company", "Unknown")
                    year = doc.metadata.get("year", "Unknown")
                    section = doc.metadata.get("context", "Unknown")
                    
                    formatted_docs.append(
                        f"[Source: Company={company}, Year={year}, Section={section}]\nContent: {doc.page_content}"
                    )
                    all_sources.append({
                        "company": company,
                        "year": year,
                        "context": section,
                        "content": doc.page_content
                    })
                return "\n\n---\n\n".join(formatted_docs) if formatted_docs else "No relevant documents found."

            # Map tools for quick lookup during execution loop
            tools_map = {search_financial_filings.name: search_financial_filings}
            llm_with_tools = llm.bind_tools([search_financial_filings], tool_choice='auto')
            
            # 3. Setup message history
            messages = [
                SystemMessage(content=(
                    "You are a helpful financial analyst assistant.\n"
                    "You have access to a search tool to find financial information from company 10-K filings.\n"
                    "If the user asks a question, first formulate a precise search query and call the search tool.\n"
                    "If you need to compare multiple companies, years, or get additional context, call the search tool multiple times.\n"
                    "Remember there is no single file comparing companies; if the question involves multiple companies, search for each separately.\n"
                    "Only answer the question based on the search results. If the information is not present, clearly state that you don't know."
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
            
            # 4. Main Agent Loop
            max_iterations = 5
            reached_max = True
            
            for iteration in range(max_iterations):
                response = invoke_llm_with_retry(llm_with_tools, messages)
                
                if response.tool_calls:
                    messages.append(response)
                    
                    for tool_call in response.tool_calls:
                        tool_name = tool_call["name"]
                        search_q = tool_call["args"].get("query", req.query)
                        yield f"\n🔍 *[LLM decided to search: '{search_q}']* \n"
                        
                        try:
                            # Safely execute through the tool wrapper directly
                            if tool_name in tools_map:
                                tool_result = tools_map[tool_name].invoke(tool_call["args"])
                            else:
                                tool_result = f"Error: Tool '{tool_name}' is not recognized."
                                
                            messages.append(ToolMessage(content=tool_result, tool_call_id=tool_call["id"]))
                            yield f"✅ *[Search completed. Tool processed results]*\n\n"
                        except Exception as e:
                            error_msg = f"Search failed: {str(e)}"
                            messages.append(ToolMessage(content=error_msg, tool_call_id=tool_call["id"]))
                            yield f"❌ *[Search failed: {str(e)}]*\n\n"
                else:
                    # No more tool calls needed; stream final content response
                    reached_max = False
                    for chunk_text in stream_llm_with_retry(llm, messages):
                        yield chunk_text
                    break
            
            # 5. Handle fallback safely if loop runs out of iterations
            if reached_max:
                yield "\n\n⚠️ *[Agent reached maximum search iterations. Generating final answer]*\n\n"
                messages.append(SystemMessage(content="You have reached the maximum iterations. Use your current context to answer the original query as best as possible."))
                for chunk_text in stream_llm_with_retry(llm, messages):
                    yield chunk_text

            
            # 6. Yield final structured metadata block
            yield "\n\n__METADATA__\n"
            yield json.dumps({"sources": all_sources})

        return StreamingResponse(token_generator(), media_type="text/plain")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Thread running utility
api_server = None
api_thread = None

def start_server():
    global api_server, api_thread
    if api_server is not None:
        print("API Server is already running.")
        return
        
    config = uvicorn.Config(app, host="127.0.0.1", port=8000, log_level="info")
    api_server = uvicorn.Server(config)
    
    def run():
        api_server.run()
        
    api_thread = threading.Thread(target=run, daemon=True)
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
    """
    Command-line interface for starting and stopping the FastAPI server.
    """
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

cli_interaction()