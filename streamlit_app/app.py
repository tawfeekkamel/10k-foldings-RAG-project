import streamlit as st
import os
import json
import shutil
import requests
import time
import pandas as pd

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
APP_API_KEY = os.getenv("APP_API_KEY", "").strip()
API_HEADERS = {"X-API-Key": APP_API_KEY} if APP_API_KEY else {}

# Page Configuration
st.set_page_config(
    page_title="RAG Financial Document Explorer",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state for performance tracking and configuration
if "perf_history" not in st.session_state:
    st.session_state.perf_history = []
if "ingest_history" not in st.session_state:
    st.session_state.ingest_history = []

# Hybrid Search Defaults
if "k_semantic" not in st.session_state:
    st.session_state.k_semantic = 25
if "k_bm25" not in st.session_state:
    st.session_state.k_bm25 = 25
if "top_n" not in st.session_state:
    st.session_state.top_n = 5
if "rrf_k" not in st.session_state:
    st.session_state.rrf_k = 60
if "use_rerank" not in st.session_state:
    st.session_state.use_rerank = True
if "rerank_model" not in st.session_state:
    st.session_state.rerank_model = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# LLM Provider Navigation Defaults
if "llm_provider" not in st.session_state:
    st.session_state.llm_provider = "Google"
if "nvidia_chat_model" not in st.session_state:
    st.session_state.nvidia_chat_model = "nvidia/nemotron-3.5-lightning-30b-a3b"
if "google_chat_model" not in st.session_state:
    st.session_state.google_chat_model = "gemma-4-26b-a4b-it"
if "google_api_key" not in st.session_state:
    st.session_state.google_api_key = ""



# Custom Styling for vibrant premium dark mode
st.markdown("""
<style>
    .reportview-container {
        background: #0f1116;
    }
    .sidebar .sidebar-content {
        background: #161920;
    }
    h1, h2, h3 {
        color: #f0f2f6 !important;
        font-family: 'Outfit', sans-serif;
    }
    .stChatInput {
        border-radius: 20px;
    }
    .stAlert {
        border-radius: 10px;
    }
    
    /* Styled custom tabs for sidebar */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 40px;
        white-space: pre-wrap;
        background-color: rgba(255, 255, 255, 0.02);
        border-radius: 6px;
        color: #9ca3af;
        font-weight: 600;
        font-size: 0.85rem;
        padding: 5px 12px;
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(255, 255, 255, 0.08) !important;
        color: #f3f4f6 !important;
        border-bottom: 2px solid #6366f1 !important;
    }
</style>
""", unsafe_allow_html=True)


DATA_DIR = "data"
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

def get_sectors():
    if not os.path.exists(DATA_DIR):
        return []
    return sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])

def get_companies(sector):
    sector_dir = os.path.join(DATA_DIR, sector)
    if not os.path.exists(sector_dir):
        return []
    return sorted([d for d in os.listdir(sector_dir) if os.path.isdir(os.path.join(sector_dir, d))])

st.title("💼 Financial RAG Document Explorer")
st.markdown("Query and index 10-K filings using NVIDIA AI endpoints and Chroma DB.")

# --- SIDEBAR: Configuration, Upload & Performance ---
with st.sidebar:
    tab_ingest, tab_perf, tab_config = st.tabs(["🗂️ Ingestion", "⚡ Performance", "⚙️ RAG Config"])
    
    with tab_ingest:
        st.header("🗂️ Data Ingestion")
        
        # 1. Sector Selection
        sectors = get_sectors()
        sector_options = sectors + ["➕ Add New Sector..."]
        selected_sector = st.selectbox("Select Sector", sector_options)
        
        if selected_sector == "➕ Add New Sector...":
            new_sector = st.text_input("New Sector Name")
            sector_to_use = new_sector.strip()
        else:
            sector_to_use = selected_sector
            
        # 2. Company Selection
        company_to_use = ""
        if sector_to_use:
            companies = get_companies(sector_to_use) if sector_to_use in sectors else []
            company_options = companies + ["➕ Add New Company..."]
            selected_company = st.selectbox("Select Company", company_options)
            
            if selected_company == "➕ Add New Company...":
                new_company = st.text_input("New Company Name")
                company_to_use = new_company.strip()
            else:
                company_to_use = selected_company
                
        # 3. Document Upload
        st.subheader("📤 Upload Document")
        uploaded_file = st.file_uploader("Upload PDF 10-K", type=["pdf"])
        
        # Ingestion Trigger
        if uploaded_file and sector_to_use and company_to_use:
            # Check if year can be inferred or set
            year = st.number_input("Document Year", min_value=2000, max_value=2100, value=2025)
            
            if st.button("🚀 Ingest Document"):
                start_ingest = time.perf_counter()
                # Setup path
                target_dir = os.path.join(DATA_DIR, sector_to_use, company_to_use)
                os.makedirs(target_dir, exist_ok=True)
                
                file_path = os.path.join(target_dir, uploaded_file.name)
                
                with st.spinner("Saving file..."):
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                        
                status_container = st.status("Processing RAG pipeline...", expanded=True)
                with status_container:
                    try:
                        st.write("1. Sending document to FastAPI server...")
                        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                        data = {
                            "sector": sector_to_use,
                            "company": company_to_use,
                            "year": str(year)
                        }
                        
                        response = requests.post(
                            f"{API_BASE_URL}/index",
                            files=files,
                            data=data,
                            headers=API_HEADERS,
                            timeout=60,
                        )
                        
                        if response.status_code == 200:
                            res_json = response.json()
                            if res_json.get("status") == "duplicate":
                                status_container.update(label="ℹ️ Already Indexed", state="complete", expanded=False)
                                st.info(res_json.get("message", "Document is already indexed."))
                            elif res_json.get("job_id"):
                                job_id = res_json["job_id"]
                                st.write(f"2. Ingestion queued (Job `{job_id[:8]}`). Polling status...")
                                while True:
                                    time.sleep(2)
                                    jr = requests.get(f"{API_BASE_URL}/jobs/{job_id}", headers=API_HEADERS, timeout=15)
                                    jr.raise_for_status()
                                    job = jr.json()
                                    if job["status"] == "completed":
                                        duration = time.perf_counter() - start_ingest
                                        st.session_state.ingest_history.append({
                                            "Document": uploaded_file.name,
                                            "Duration (s)": duration,
                                            "Company": company_to_use
                                        })
                                        status_container.update(label=f"✅ Ingestion Complete! ({duration:.2f}s)", state="complete", expanded=False)
                                        st.success(f"Indexed {job['chunks_created']} chunks for {company_to_use} in {duration:.2f}s!")
                                        st.rerun()
                                    elif job["status"] == "failed":
                                        raise Exception(job.get("error") or "Background ingestion failed.")
                            else:
                                duration = time.perf_counter() - start_ingest
                                status_container.update(label=f"✅ Ingestion Complete! ({duration:.2f}s)", state="complete", expanded=False)
                                st.rerun()
                        else:
                            raise Exception(f"Server returned status code {response.status_code}: {response.text}")
                    except Exception as e:
                        status_container.update(label="❌ Ingestion Failed!", state="error", expanded=True)
                        st.error(f"Error: {str(e)}")
                        
        # Show active DB info
        st.markdown("---")
        st.subheader("📊 Database Status")
        try:
            response = requests.get(f"{API_BASE_URL}/status", headers=API_HEADERS, timeout=10)
            if response.status_code == 200:
                status_data = response.json()
                total_chunks = status_data.get("total_chunks", 0)
                companies = status_data.get("companies", {})
                st.metric("Total Indexed Chunks", total_chunks)
                if total_chunks > 0 and companies:
                    st.markdown("**Companies in Vector DB:**")
                    for company in sorted(companies.keys()):
                        st.markdown(f"- {company}")
            else:
                st.info("Vector database is currently empty or initializing.")
        except Exception as e:
            st.info("Vector database is currently empty or initializing.")

    with tab_perf:
        st.header("⚡ Performance Dashboard")
        st.markdown("Real-time latency and throughput analytics.")
        
        # Ingestion metrics
        if st.session_state.ingest_history:
            st.subheader("📤 Document Ingestion")
            latest_ingest = st.session_state.ingest_history[-1]
            st.markdown(
                f"""
                <div style="background: rgba(255, 255, 255, 0.03); border-left: 4px solid #8b5cf6; border-radius: 6px; padding: 12px; margin-bottom: 15px;">
                    <div style="color: #a78bfa; font-size: 0.8rem; text-transform: uppercase; font-weight: bold; letter-spacing: 0.05em;">Latest Ingestion</div>
                    <div style="color: #f3f4f6; font-size: 1.0rem; font-weight: 600; margin-top: 2px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">{latest_ingest['Document']}</div>
                    <div style="color: #a78bfa; font-size: 1.4rem; font-weight: 700; margin-top: 5px;">{latest_ingest['Duration (s)']:.2f}s</div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
        if not st.session_state.perf_history:
            st.info("No queries executed yet. Submit a query to see performance metrics.")
        else:
            latest_perf = st.session_state.perf_history[-1]
            avg_latency = sum(x['Total (s)'] for x in st.session_state.perf_history) / len(st.session_state.perf_history)
            
            # Glassmorphic KPI Cards
            st.subheader("⏱️ Latest Latency")
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(
                    f"""
                    <div style="background: rgba(255, 255, 255, 0.03); border-left: 4px solid #10b981; border-radius: 6px; padding: 12px; margin-bottom: 10px;">
                        <div style="color: #34d399; font-size: 0.75rem; text-transform: uppercase; font-weight: bold; letter-spacing: 0.05em;">Total Time</div>
                        <div style="color: #f3f4f6; font-size: 1.5rem; font-weight: 700; margin-top: 2px;">{latest_perf['Total (s)']:.2f}s</div>
                        <div style="color: #9ca3af; font-size: 0.7rem; margin-top: 2px;">Avg: {avg_latency:.2f}s</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            with col2:
                st.markdown(
                    f"""
                    <div style="background: rgba(255, 255, 255, 0.03); border-left: 4px solid #06b6d4; border-radius: 6px; padding: 12px; margin-bottom: 10px;">
                        <div style="color: #22d3ee; font-size: 0.75rem; text-transform: uppercase; font-weight: bold; letter-spacing: 0.05em;">LLM Speed</div>
                        <div style="color: #f3f4f6; font-size: 1.5rem; font-weight: 700; margin-top: 2px;">{latest_perf['Speed (tok/s)']:.1f} t/s</div>
                        <div style="color: #9ca3af; font-size: 0.7rem; margin-top: 2px;">{latest_perf['Token Count']} tokens</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                
            col3, col4 = st.columns(2)
            with col3:
                st.markdown(
                    f"""
                    <div style="background: rgba(255, 255, 255, 0.03); border-left: 4px solid #3b82f6; border-radius: 6px; padding: 12px; margin-bottom: 10px;">
                        <div style="color: #60a5fa; font-size: 0.75rem; text-transform: uppercase; font-weight: bold; letter-spacing: 0.05em;">Retrieve</div>
                        <div style="color: #f3f4f6; font-size: 1.3rem; font-weight: 700; margin-top: 2px;">{latest_perf['Retrieve (s)']:.2f}s</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            with col4:
                st.markdown(
                    f"""
                    <div style="background: rgba(255, 255, 255, 0.03); border-left: 4px solid #f59e0b; border-radius: 6px; padding: 12px; margin-bottom: 10px;">
                        <div style="color: #fbbf24; font-size: 0.75rem; text-transform: uppercase; font-weight: bold; letter-spacing: 0.05em;">Generation</div>
                        <div style="color: #f3f4f6; font-size: 1.3rem; font-weight: 700; margin-top: 2px;">{latest_perf['LLM Generation (s)']:.2f}s</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            
            # Chart 1: Latest Latency Breakdown
            st.subheader("📊 Latency Breakdown")
            breakdown_data = pd.DataFrame({
                "Seconds": [latest_perf["Retrieve (s)"], latest_perf["LLM Generation (s)"]]
            }, index=["Retrieve", "LLM Gen"])
            st.bar_chart(breakdown_data, height=180)
            
            # Chart 2: Historical Latency Trend
            st.subheader("📈 Latency Trend")
            df_history = pd.DataFrame(st.session_state.perf_history)
            trend_data = df_history[["Query", "Retrieve (s)", "LLM Generation (s)", "Total (s)"]].set_index("Query")
            st.line_chart(trend_data, height=220)
            
            # Detailed Session Logs
            st.subheader("📜 Session Logs")
            with st.expander("View Query Performance Logs", expanded=False):
                log_df = df_history[["Query Text", "Retrieve (s)", "LLM Generation (s)", "Total (s)", "Speed (tok/s)"]]
                st.dataframe(log_df, use_container_width=True)

    with tab_config:
        st.header("⚙️ RAG Configuration")
        
        st.subheader("🤖 LLM Agent Settings")
        st.radio(
            "LLM Provider",
            options=["NVIDIA", "Google"],
            horizontal=True,
            key="llm_provider"
        )
        
        if st.session_state.llm_provider == "Google":
            st.selectbox(
                "Gemini Model",
                options=["gemma-4-26b-a4b-it", "gemma-4-31b-it"],
                key="google_chat_model"
            )
            st.text_input(
                "Google Gemini API Key",
                type="password",
                key="google_api_key",
                help="If left blank, the server will try to read GEMINI_API_KEY from environment variables."
            )
        else:
            st.selectbox(
                "NVIDIA Chat Model",
                options=["nvidia/nemotron-3.5-lightning-30b-a3b", "nvidia/nemotron-3-ultra-550b-a55b", "mistralai/mistral-large-4-1t-a52b"],
                key="nvidia_chat_model"
            )
            
        st.subheader("🔍 Retrieval Settings")
        st.markdown("Adjust parameters for the hybrid search and reranking pipeline.")
        
        st.slider(
            "Semantic Candidates (k)",
            min_value=1,
            max_value=50,
            value=25,
            key="k_semantic",
            help="Number of chunks to retrieve using vector similarity search."
        )
        
        st.slider(
            "BM25 Candidates (k)",
            min_value=1,
            max_value=50,
            value=25,
            key="k_bm25",
            help="Number of chunks to retrieve using keyword search."
        )
        
        st.slider(
            "Final Chunks (Top N)",
            min_value=1,
            max_value=10,
            value=5,
            key="top_n",
            help="Final number of retrieved chunks to send to the LLM."
        )
        
        st.slider(
            "RRF Constant (k)",
            min_value=10,
            max_value=100,
            value=60,
            key="rrf_k",
            help="Constant used in Reciprocal Rank Fusion scoring."
        )
        
        st.checkbox(
            "Enable Neural Reranking",
            value=True,
            key="use_rerank",
            help="Use a cross-encoder reranker to re-order candidate documents."
        )
        
        st.selectbox(
            "Reranker Model",
            options=["cross-encoder/ms-marco-MiniLM-L-6-v2", "nvidia/llama-nemotron-rerank-vl-1b-v2"],
            key="rerank_model",
            disabled=not st.session_state.use_rerank
        )

# --- MAIN PANEL: Chat Interface ---
# Initialize session state for messages
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message and message["sources"]:
            with st.expander("📚 View Retrieval Sources"):
                for idx, src in enumerate(message["sources"]):
                    st.markdown(f"**Source {idx+1}: {src['company']} ({src['year']})** - {src['context']}")
                    st.code(src['content'], language='markdown')

# Chat Input
if user_query := st.chat_input("Ask a question about the financial filings (e.g. 'What is Apple's net profit in 2025?')"):
    # Display user message
    with st.chat_message("user"):
        st.markdown(user_query)
    
    st.session_state.messages.append({"role": "user", "content": user_query})
    
    # Generate response
    with st.chat_message("assistant"):
        try:
            # Prepare chat history payload (exclude the current user query which is already appended)
            history_payload = []
            if len(st.session_state.messages) > 1:
                for msg in st.session_state.messages[:-1]:
                    history_payload.append({
                        "role": msg["role"],
                        "content": msg["content"]
                    })
            
            # Prepare payload with query and RAG search config parameters
            payload = {
                "query": user_query,
                "k_semantic": st.session_state.k_semantic,
                "k_bm25": st.session_state.k_bm25,
                "top_n": st.session_state.top_n,
                "rrf_k": st.session_state.rrf_k,
                "use_rerank": st.session_state.use_rerank,
                "rerank_model": st.session_state.rerank_model,
                "llm_provider": st.session_state.llm_provider,
                "model_name": st.session_state.google_chat_model if st.session_state.llm_provider == "Google" else st.session_state.nvidia_chat_model,
                "google_api_key": st.session_state.google_api_key,
                "history": history_payload
            }
            
            start_chat = time.perf_counter()
            
            # Request LLM agent streaming
            def response_generator():
                with requests.post(
                    f"{API_BASE_URL}/chat",
                    json=payload,
                    headers=API_HEADERS,
                    stream=True,
                    timeout=300,
                ) as r:
                    r.raise_for_status()
                    for chunk in r.iter_content(chunk_size=None, decode_unicode=True):
                        if chunk:
                            yield chunk
            
            # Reset current metadata session keys
            st.session_state.current_sources = []
            st.session_state.current_retrieve_s = 0.0
            
            # Filter stream safely so multi-chunk __METADATA__ JSON is never truncated
            def filter_stream(chunks):
                marker = "__METADATA__\n"
                buffer = ""
                in_metadata = False
                meta_buffer = ""

                for chunk in chunks:
                    if in_metadata:
                        meta_buffer += chunk
                        continue

                    buffer += chunk
                    if marker in buffer:
                        text_part, rest = buffer.split(marker, 1)
                        if text_part:
                            yield text_part
                        meta_buffer = rest
                        buffer = ""
                        in_metadata = True
                    elif len(buffer) > len(marker):
                        yield buffer[:-len(marker)]
                        buffer = buffer[-len(marker):]

                if not in_metadata and buffer:
                    yield buffer

                if meta_buffer.strip():
                    try:
                        meta = json.loads(meta_buffer.strip())
                        st.session_state.current_sources = meta.get("sources", [])
                        st.session_state.current_retrieve_s = float(meta.get("retrieve_s", 0.0))
                    except Exception as e:
                        print(f"Error parsing metadata JSON: {e}")
                        
            # Write stream to UI
            full_response = st.write_stream(filter_stream(response_generator()))
            total_time = time.perf_counter() - start_chat
            retrieve_time = st.session_state.current_retrieve_s
            chat_time = max(0.0, total_time - retrieve_time)
            
            # Calculate metrics
            word_count = len(full_response.split())
            tokens_est = int(word_count * 1.3)
            tokens_per_sec = tokens_est / chat_time if chat_time > 0 else 0
            
            st.session_state.perf_history.append({
                "Query": f"Q{len(st.session_state.perf_history) + 1}",
                "Query Text": user_query[:40] + "..." if len(user_query) > 40 else user_query,
                "Retrieve (s)": retrieve_time,
                "LLM Generation (s)": chat_time,
                "Total (s)": total_time,
                "Speed (tok/s)": tokens_per_sec,
                "Token Count": tokens_est
            })
            
            # Retrieve sources parsed from stream
            sources = st.session_state.current_sources
            
            # Display sources
            if sources:
                with st.expander("📚 View Retrieval Sources"):
                    for idx, src in enumerate(sources):
                        st.markdown(f"**Source {idx+1}: {src['company']} ({src['year']})** - {src['context']}")
                        st.code(src['content'], language='markdown')
            
            # Add assistant message to history
            st.session_state.messages.append({
                "role": "assistant",
                "content": full_response,
                "sources": sources
            })
            
            # Rerun to update performance stats in sidebar
            st.rerun()
            
        except Exception as e:
            st.error(f"Error querying Chat model: {str(e)}")
