import os
import re
from typing import List
from dotenv import load_dotenv

load_dotenv()
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings, ChatNVIDIA, NVIDIARerank
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from rank_bm25 import BM25Okapi
from tenacity import retry, stop_after_attempt, wait_exponential

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
NVIDIA_RERANK_API_KEY = os.getenv("NVIDIA_RERANK_API_KEY", NVIDIA_API_KEY)

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=6),
    reraise=True
)
def rerank_with_retry(reranker, query, documents):
    """Executes NVIDIARerank with exponential backoff retry."""
    return reranker.compress_documents(query=query, documents=documents)

def docling_load_documents(file: str):
    """
    Loads document (PDF) and exports it to markdown.
    Saves cache file in the same directory.
    """
    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = False

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options,
                backend=PyPdfiumDocumentBackend
            )
        }
    )
    md_file = file.replace(".pdf", ".md")
    if not os.path.exists(md_file):
        doc = converter.convert(file).document.export_to_markdown()
        with open(md_file, "w", encoding="utf-8") as f:
            f.write(doc)
        return doc
    else:
        with open(md_file, "r", encoding="utf-8") as f:
            return f.read()

def chunk_markdown_advanced(md_text, global_metadata=None, max_sentences_per_chunk=3, min_sentences_per_chunk=2):
    """
    Advanced hierarchical chunking of markdown documents, tracking section headers and tables.
    """
    global_metadata = global_metadata or {}
    
    header_pattern = re.compile(r'^(#{1,6})\s+(.*)$')
    table_row_pattern = re.compile(r'^\s*\|.*\|\s*$')
    
    current_hierarchy = {}
    raw_sections = []
    lines = md_text.splitlines()
    
    in_code_block = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            
        header_match = header_pattern.match(line) if not in_code_block else None
        
        if header_match:
            level = len(header_match.group(1))
            title = header_match.group(2).strip()
            
            current_hierarchy[level] = title
            for l in list(current_hierarchy.keys()):
                if l > level:
                    del current_hierarchy[l]
                    
            raw_sections.append({
                "context": " > ".join([current_hierarchy[k] for k in sorted(current_hierarchy.keys())]),
                "lines": []
            })
        else:
            if not raw_sections:
                raw_sections.append({"context": "Root", "lines": []})
            raw_sections[-1]["lines"].append(line)

    final_chunks = []
    
    for section in raw_sections:
        context = section["context"]
        section_lines = section["lines"]
        
        blocks = []
        current_block = []
        in_table = False
        in_code = False
        
        for line in section_lines:
            stripped = line.strip()
            
            if stripped.startswith("```"):
                if not in_code:
                    if current_block:
                        blocks.append(("\n".join(current_block).strip(), "table" if in_table else "text"))
                        current_block = []
                    in_code = True
                    in_table = False
                current_block.append(line)
                if len(current_block) > 1 and stripped.startswith("```"):
                    blocks.append(("\n".join(current_block).strip(), "code"))
                    current_block = []
                    in_code = False
                continue
            
            if in_code:
                current_block.append(line)
                continue
                
            is_table_line = bool(table_row_pattern.match(line))
            if is_table_line:
                if not in_table and current_block:
                    blocks.append(("\n".join(current_block).strip(), "text"))
                    current_block = []
                in_table = True
                current_block.append(line)
            else:
                if in_table and current_block:
                    blocks.append(("\n".join(current_block).strip(), "table"))
                    current_block = []
                in_table = False
                
                if stripped == "":
                    if current_block:
                        blocks.append(("\n".join(current_block).strip(), "text"))
                        current_block = []
                else:
                    current_block.append(line)
                    
        if current_block:
            blocks.append(("\n".join(current_block).strip(), "code" if in_code else ("table" if in_table else "text")))

        section_text_buffer = []

        def flush_text_buffer():
            if not section_text_buffer:
                return
                
            temp_chunks = []
            current_chunk = []
            
            for sentence in section_text_buffer:
                current_chunk.append(sentence)
                if len(current_chunk) == max_sentences_per_chunk:
                    temp_chunks.append(current_chunk)
                    current_chunk = []
                    
            if current_chunk:
                if len(current_chunk) < min_sentences_per_chunk and temp_chunks:
                    temp_chunks[-1].extend(current_chunk)
                else:
                    temp_chunks.append(current_chunk)
                    
            for chunk_group in temp_chunks:
                final_chunks.append({
                    "metadata": {**global_metadata, "context": context, "type": "text"},
                    "content": " ".join(chunk_group)
                })
            
            section_text_buffer.clear()

        for block, block_type in blocks:
            if not block:
                continue
                
            if block_type == "table":
                flush_text_buffer()
                
                table_lines = block.splitlines()
                if len(table_lines) < 2:
                    continue
                
                header_row = table_lines[0]
                separator_row = table_lines[1]
                data_rows = table_lines[2:] if len(table_lines) > 2 else []
                
                row_slice_size = 5
                for r_idx in range(0, max(1, len(data_rows)), row_slice_size):
                    slice_rows = data_rows[r_idx : r_idx + row_slice_size]
                    rebuilt_table = [header_row, separator_row] + slice_rows
                    
                    final_chunks.append({
                        "metadata": {**global_metadata, "context": context, "type": "table_slice"},
                        "content": "\n".join(rebuilt_table)
                    })
                    
            elif block_type == "code":
                flush_text_buffer()
                
                final_chunks.append({
                    "metadata": {**global_metadata, "context": context, "type": "code_block"},
                    "content": block
                })
                
            else:
                sentences = re.split(r'(?<=[.!?])\s+', block)
                sentences = [s.strip() for s in sentences if s.strip()]
                section_text_buffer.extend(sentences)
                
        flush_text_buffer()
                    
    return final_chunks

def initialize_embeddings(model_name: str = "nvidia/nemotron-3.5-embed-1b"):
    """
    Initializes and returns the NVIDIAEmbeddings model.
    """
    os.environ["NVIDIA_API_KEY"] = NVIDIA_API_KEY
    return NVIDIAEmbeddings(model=model_name)

def create_vector_store(chunks, embeddings, persist_directory: str = "./chroma_db_nv_e5"):
    """
    Creates/updates a Chroma vector store from raw dictionary chunks and embeddings.
    """
    cleaned_chunks = []
    for raw_chunk in chunks:
        content = raw_chunk.get("content", "")
        metadata = raw_chunk.get("metadata", {})
        
        cleaned_metadata = {}
        for k, v in metadata.items():
            if isinstance(v, (str, int, float, bool)):
                cleaned_metadata[k] = v
            elif isinstance(v, list) and all(isinstance(x, (str, int, float, bool)) for x in v):
                cleaned_metadata[k] = v
            elif v is None:
                cleaned_metadata[k] = v
            else:
                cleaned_metadata[k] = str(v)
                
        doc = Document(page_content=content, metadata=cleaned_metadata)
        cleaned_chunks.append(doc)

    BATCH_SIZE = 100  
    vector_store = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
        collection_name="nv_e5_collection"
    )

    for i in range(0, len(cleaned_chunks), BATCH_SIZE):
        batch_chunks = cleaned_chunks[i:i + BATCH_SIZE]
        try:
            vector_store.add_documents(documents=batch_chunks)
        except Exception as batch_err:
            print(f"Batch {i}-{i + len(batch_chunks)} failed ({batch_err}); falling back to per-chunk indexing...")
            for j, single_doc in enumerate(batch_chunks):
                try:
                    vector_store.add_documents(documents=[single_doc])
                except Exception as chunk_err:
                    sec = single_doc.metadata.get("context", "Unknown")
                    print(f"Skipping chunk {i + j} (section='{sec}'): {chunk_err}")
            
    return vector_store

_bm25_cache = {}
_local_reranker_cache = {}
_vector_store_cache = None


def extract_text_content(content) -> str:
    """Extracts plain text from either a string or a list of content blocks (e.g. Gemma 4 thinking + text)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "".join(parts)
    return str(content)


def extract_thinking_content(msg_or_chunk) -> str:
    """Extracts reasoning/thinking text from Gemma 4 content blocks or NVIDIA reasoning_content."""
    parts = []
    content = getattr(msg_or_chunk, "content", None)
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") in ("thinking", "reasoning"):
                t = item.get("thinking") or item.get("reasoning") or item.get("text") or ""
                if t:
                    parts.append(t)
    extra = getattr(msg_or_chunk, "additional_kwargs", None) or {}
    rc = extra.get("reasoning_content")
    if isinstance(rc, str) and rc:
        parts.append(rc)
    return "".join(parts)


def _resolve_company_name(company: str, available_companies: List[str]):
    """Resolves a user/LLM company string (e.g. 'Apple Inc.' or 'JPMorgan') to the exact metadata value."""
    if not company:
        return None
    q = company.strip().lower()
    if not q:
        return None
    # Exact case-insensitive match first
    for c in available_companies:
        if c.lower() == q:
            return c
    # Substring match either way
    for c in available_companies:
        cl = c.lower()
        if q in cl or cl in q:
            return c
    # Common ticker / shorthand aliases
    aliases = {
        "aapl": "Apple",
        "msft": "Microsoft",
        "jpm": "JPMorgan Chase",
        "bac": "Bank of America",
        "bofa": "Bank of America",
    }
    if q in aliases and aliases[q] in available_companies:
        return aliases[q]
    return None


def _get_bm25_index(vs, company_filter=None):
    """Builds and caches BM25Okapi index over Chroma documents (full corpus or per company)."""
    global _bm25_cache
    all_ids = vs.get(include=[])["ids"]
    total_count = len(all_ids)
    cache_key = (total_count, company_filter or "__ALL__")
    if cache_key in _bm25_cache:
        return _bm25_cache[cache_key]

    # Populate full corpus cache first if missing or stale
    full_key = (total_count, "__FULL_RAW__")
    if full_key not in _bm25_cache:
        _bm25_cache.clear()
        db_data = vs.get(include=["documents", "metadatas"])
        docs = db_data.get("documents", [])
        metas = db_data.get("metadatas", [])
        companies = sorted({m.get("company") for m in metas if m and m.get("company")})
        index_lookup = {}
        for idx_i, (d_text, m_dict) in enumerate(zip(docs, metas)):
            m_dict = m_dict or {}
            key = (m_dict.get("company", ""), m_dict.get("source_file", ""), d_text)
            if key not in index_lookup:
                index_lookup[key] = idx_i
        _bm25_cache[full_key] = (docs, metas, companies, index_lookup)
    else:
        docs, metas, companies, index_lookup = _bm25_cache[full_key]

    if company_filter:
        filtered = [(d, m) for d, m in zip(docs, metas) if m and m.get("company") == company_filter]
        sub_docs = [d for d, _ in filtered]
        sub_metas = [m for _, m in filtered]
    else:
        sub_docs, sub_metas = docs, metas

    tokenized = [re.findall(r"\w+", doc.lower()) for doc in sub_docs]
    bm25 = BM25Okapi(tokenized) if tokenized else None
    result = (sub_docs, sub_metas, bm25, companies)
    _bm25_cache[cache_key] = result
    return result


def _rerank_local(query: str, documents: List[Document], model_name: str, top_n: int) -> List[tuple]:
    """Reranks documents locally using a HuggingFace cross-encoder (transformers + torch)."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    if model_name not in _local_reranker_cache:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        model.eval()
        _local_reranker_cache[model_name] = (tokenizer, model)
    else:
        tokenizer, model = _local_reranker_cache[model_name]

    pairs = [(query, doc.page_content) for doc in documents]
    with torch.no_grad():
        inputs = tokenizer(
            pairs,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        scores = model(**inputs).logits.squeeze(-1)
        if scores.ndim == 0:
            scores = scores.unsqueeze(0)
        scores_list = scores.tolist()

    scored = sorted(zip(documents, scores_list), key=lambda x: x[1], reverse=True)
    return [(doc, float(score)) for doc, score in scored[:top_n]]


def get_vector_store(persist_directory: str = "./chroma_db_nv_e5"):
    """
    Retrieves the existing Chroma vector store (cached for reuse).
    """
    global _vector_store_cache
    if _vector_store_cache is not None and persist_directory == "./chroma_db_nv_e5":
        return _vector_store_cache
    embeddings = initialize_embeddings()
    vs = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
        collection_name="nv_e5_collection"
    )
    if persist_directory == "./chroma_db_nv_e5":
        _vector_store_cache = vs
    return vs

def _expand_with_neighbors(vs, ranked_results: List[tuple], window: int = 1) -> List[tuple]:
    """
    Small-to-Big expansion: expands each retrieved chunk with its +-window adjacent chunks
    from the same (company, source_file, context) section, stitching consecutive table_slices cleanly.
    """
    if window <= 0 or not ranked_results:
        return ranked_results

    all_ids = vs.get(include=[])["ids"]
    full_key = (len(all_ids), "__FULL_RAW__")
    if full_key not in _bm25_cache:
        _get_bm25_index(vs, company_filter=None)
    docs, metas, _, index_lookup = _bm25_cache[full_key]

    expanded = []
    seen_indices = set()
    for doc, score in ranked_results:
        meta = doc.metadata or {}
        comp = meta.get("company", "")
        src = meta.get("source_file", "")
        ctx = meta.get("context", "")
        center_idx = index_lookup.get((comp, src, doc.page_content))

        if center_idx is None:
            expanded.append((doc, score))
            continue

        # Collect adjacent chunks in the same company/file/section
        neighbor_idxs = []
        for i in range(max(0, center_idx - window), min(len(docs), center_idx + window + 1)):
            m = metas[i] or {}
            if m.get("company", "") == comp and m.get("source_file", "") == src and m.get("context", "") == ctx:
                if i not in seen_indices:
                    neighbor_idxs.append(i)

        if not neighbor_idxs:
            # Already fully covered by a higher-ranked chunk's expanded window
            continue

        seen_indices.update(neighbor_idxs)

        # Stitch chunks cleanly (avoid repeating Markdown table headers on adjacent table_slice chunks)
        stitched_parts = []
        prev_table_header = None
        for i in neighbor_idxs:
            chunk_text = docs[i]
            chunk_type = (metas[i] or {}).get("type", "")
            if chunk_type == "table_slice":
                lines = chunk_text.splitlines()
                if len(lines) >= 2:
                    header_sig = (lines[0], lines[1])
                    if prev_table_header == header_sig:
                        # Append only data rows directly onto the previous table
                        if len(lines) > 2 and stitched_parts:
                            stitched_parts[-1] = stitched_parts[-1] + "\n" + "\n".join(lines[2:])
                        continue
                    prev_table_header = header_sig
                else:
                    prev_table_header = None
            else:
                prev_table_header = None
            stitched_parts.append(chunk_text)

        new_meta = {**meta, "expanded_chunks": len(neighbor_idxs)}
        expanded.append((Document(page_content="\n\n".join(stitched_parts), metadata=new_meta), score))

    return expanded


def retrieve_hybrid_search(
    query: str,
    k_semantic: int = 25,
    k_bm25: int = 25,
    top_n: int = 5,
    rrf_k: int = 60,
    use_rerank: bool = True,
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    company: str = None,
    expand_neighbors: int = 1,
) -> List[tuple]:
    """
    Performs hybrid search combining Chroma vector search and cached BM25,
    with optional company metadata filtering, RRF fusion, local/NVIDIA reranking,
    and Small-to-Big neighbor expansion.
    """
    vs = get_vector_store()

    # Resolve optional company filter against known companies in Chroma
    _, _, _, available_companies = _get_bm25_index(vs, company_filter=None)
    resolved_company = _resolve_company_name(company, available_companies) if company else None

    # 1. Semantic Search
    try:
        search_kwargs = {"k": k_semantic}
        if resolved_company:
            search_kwargs["filter"] = {"company": resolved_company}
        semantic_results = vs.similarity_search_with_score(query, **search_kwargs)
    except Exception as e:
        print(f"Semantic search failed: {str(e)}")
        semantic_results = []

    # 2. Cached BM25 Search
    bm25_docs = []
    try:
        documents, metadatas, bm25, _ = _get_bm25_index(vs, company_filter=resolved_company)
        if documents and bm25 is not None:
            tokenized_query = re.findall(r'\w+', query.lower())
            bm25_scores = bm25.get_scores(tokenized_query)

            bm25_results = []
            for idx, score in enumerate(bm25_scores):
                if score > 0:
                    bm25_results.append((documents[idx], metadatas[idx], score))

            bm25_results.sort(key=lambda x: x[2], reverse=True)
            bm25_results = bm25_results[:k_bm25]

            bm25_docs = [Document(page_content=text, metadata=meta) for text, meta, _ in bm25_results]
    except Exception as e:
        print(f"BM25 search failed: {str(e)}")
        bm25_docs = []

    if not semantic_results and not bm25_docs:
        return []

    # 3. Reciprocal Rank Fusion (RRF)
    doc_map = {}
    semantic_ranks = {}
    for idx, (doc, _) in enumerate(semantic_results):
        doc_map[doc.page_content] = doc
        semantic_ranks[doc.page_content] = idx + 1
        
    bm25_ranks = {}
    for idx, doc in enumerate(bm25_docs):
        doc_map[doc.page_content] = doc
        bm25_ranks[doc.page_content] = idx + 1
        
    rrf_scores = {}
    for content, doc in doc_map.items():
        sem_rank = semantic_ranks.get(content, None)
        bm_rank = bm25_ranks.get(content, None)
        
        score = 0.0
        if sem_rank is not None:
            score += 1.0 / (rrf_k + sem_rank)
        if bm_rank is not None:
            score += 1.0 / (rrf_k + bm_rank)
            
        rrf_scores[content] = score

    sorted_contents = sorted(doc_map.keys(), key=lambda c: rrf_scores[c], reverse=True)
    top_candidates = [doc_map[c] for c in sorted_contents]

    # 4. Reranking (Local Cross-Encoder or NVIDIA Rerank)
    final_results = None
    if use_rerank and top_candidates:
        rerank_candidates = top_candidates[:35]
        if rerank_model.startswith("nvidia/"):
            try:
                reranker = NVIDIARerank(model=rerank_model, top_n=top_n, api_key=NVIDIA_RERANK_API_KEY)
                reranked_docs = rerank_with_retry(reranker, query, rerank_candidates)
                results = []
                for doc in reranked_docs:
                    score = getattr(doc, "relevance_score", doc.metadata.get("relevance_score", 0.0))
                    results.append((doc, float(score)))
                final_results = results
            except Exception as e:
                print(f"NVIDIA Reranking failed, falling back to local cross-encoder: {str(e)}")
                rerank_model = "cross-encoder/ms-marco-MiniLM-L-6-v2"

        if final_results is None:
            try:
                final_results = _rerank_local(query, rerank_candidates, model_name=rerank_model, top_n=top_n)
            except Exception as e:
                print(f"Local reranking failed, falling back to RRF: {str(e)}")

    # Fallback to pure RRF top_n
    if final_results is None:
        final_results = [(doc, rrf_scores[doc.page_content]) for doc in top_candidates[:top_n]]

    # 5. Small-to-Big Neighbor Expansion
    if expand_neighbors > 0:
        final_results = _expand_with_neighbors(vs, final_results, window=expand_neighbors)

    return final_results


def run_agentic_rag(
    query: str,
    llm_provider: str = "Google",
    model_name: str = "gemma-4-26b-a4b-it",
    k_semantic: int = 25,
    k_bm25: int = 25,
    top_n: int = 5,
    rrf_k: int = 60,
    use_rerank: bool = True,
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    expand_neighbors: int = 1,
    max_iterations: int = 5,
):
    """
    Runs the multi-step agentic RAG loop with company-aware search_financial_filings tool.
    Returns (answer_text, all_sources, tool_call_log).
    """
    from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
    from langchain_core.tools import tool

    if llm_provider.lower() == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        g_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        llm = ChatGoogleGenerativeAI(
            model=model_name or "gemma-4-26b-a4b-it",
            google_api_key=g_key,
            temperature=0.0,
        )
    else:
        llm = ChatNVIDIA(
            model=model_name or "nvidia/nemotron-3.5-lightning-30b-a3b",
            nvidia_api_key=NVIDIA_API_KEY,
            timeout=180,
        )

    all_sources = []
    tool_call_log = []

    @tool
    def search_financial_filings(query: str, company: str = "") -> str:
        """
        Search the indexed FY2025 10-K filings for relevant passages.
        Optional `company` filter: one of 'Apple', 'Microsoft', 'JPMorgan Chase', 'Bank of America', or '' for all.
        For comparative questions involving multiple companies, call this tool separately for each company.
        """
        tool_call_log.append({"query": query, "company": company})
        results = retrieve_hybrid_search(
            query=query,
            k_semantic=k_semantic,
            k_bm25=k_bm25,
            top_n=top_n,
            rrf_k=rrf_k,
            use_rerank=use_rerank,
            rerank_model=rerank_model,
            company=company or None,
            expand_neighbors=expand_neighbors,
        )
        formatted_docs = []
        for doc, score in results:
            comp = doc.metadata.get("company", "Unknown")
            year = doc.metadata.get("year", "Unknown")
            section = doc.metadata.get("context", "Unknown")
            formatted_docs.append(
                f"[Source: Company={comp}, Year={year}, Section={section}]\nContent: {doc.page_content}"
            )
            all_sources.append({
                "company": comp,
                "year": year,
                "context": section,
                "content": doc.page_content,
            })
        return "\n\n---\n\n".join(formatted_docs) if formatted_docs else "No relevant documents found."

    llm_with_tools = llm.bind_tools([search_financial_filings])

    messages = [
        SystemMessage(content=(
            "You are a helpful financial analyst assistant.\n"
            "You have access to `search_financial_filings(query, company)` covering FY2025 10-K filings for "
            "Apple, Microsoft, JPMorgan Chase, and Bank of America.\n"
            "Always pass the `company` argument when the question refers to a specific company.\n"
            "If a question compares multiple companies or asks about multiple distinct topics (e.g., risk factors AND financial metrics), "
            "call the search tool separately for each company or topic.\n"
            "Use concise, targeted search queries (avoid filler words like 'Form 10-K' that match boilerplate certifications).\n"
            "Answer ONLY based on the retrieved search results. If the information is not present in the 2025 10-K filings, clearly state that it is not contained in the provided documents."
        )),
        HumanMessage(content=query),
    ]

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=1, min=2, max=12), reraise=True)
    def _invoke(model, msgs):
        return model.invoke(msgs)

    for _ in range(max_iterations):
        response = _invoke(llm_with_tools, messages)
        if response.tool_calls:
            messages.append(response)
            for tc in response.tool_calls:
                try:
                    res = search_financial_filings.invoke(tc["args"])
                except Exception as e:
                    res = f"Search failed: {e}"
                messages.append(ToolMessage(content=res, tool_call_id=tc["id"]))
        else:
            return extract_text_content(response.content).strip(), all_sources, tool_call_log

    messages.append(SystemMessage(content="You have reached the maximum search steps. Provide your final grounded answer using the context gathered so far."))
    final_resp = _invoke(llm, messages)
    return extract_text_content(final_resp.content).strip(), all_sources, tool_call_log

def query_llm_with_context(query: str, context: str, model_name: str = "nvidia/nemotron-3.5-lightning-30b-a3b"):
    """
    Queries NVIDIA Chat Model with retrieved context. Returns a stream.
    """
    os.environ["NVIDIA_API_KEY"] = NVIDIA_API_KEY
    llm = ChatNVIDIA(model=model_name, timeout=180)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful financial analyst assistant.\n"
                   "Answer the user's question using only the provided context below. "
                   "If the answer is not contained in the context, clearly state that you don't know based on the documents. "
                   "Do not make up information under any circumstances.\n\n"
                   "Context:\n{context}"),
        ("human", "{query}")
    ])
    
    chain = prompt | llm | StrOutputParser()
    return chain.stream({"query": query, "context": context})

