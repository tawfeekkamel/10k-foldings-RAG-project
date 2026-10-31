import os
import re
from typing import List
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

def initialize_embeddings(model_name: str = "nvidia/llama-nemotron-embed-1b-v2"):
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
        vector_store.add_documents(documents=batch_chunks)
            
    return vector_store

def get_vector_store(persist_directory: str = "./chroma_db_nv_e5"):
    """
    Retrieves the existing Chroma vector store.
    """
    embeddings = initialize_embeddings()
    return Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
        collection_name="nv_e5_collection"
    )

def retrieve_hybrid_search(
    query: str,
    k_semantic: int = 10,
    k_bm25: int = 10,
    top_n: int = 5,
    rrf_k: int = 60,
    use_rerank: bool = True,
    rerank_model: str = "nvidia/llama-nemotron-rerank-vl-1b-v2"
) -> List[tuple]:
    """
    Performs hybrid search combining Chroma vector search and BM25,
    merging results via Reciprocal Rank Fusion (RRF), and optional NVIDIA Reranking.
    """
    # 1. Semantic Search
    try:
        vs = get_vector_store()
        semantic_results = vs.similarity_search_with_score(query, k=k_semantic)
    except Exception as e:
        print(f"Semantic search failed: {str(e)}")
        semantic_results = []

    # 2. BM25 Search
    bm25_docs = []
    try:
        db_data = vs.get(include=["documents", "metadatas"])
        documents = db_data.get("documents", [])
        metadatas = db_data.get("metadatas", [])
        
        if documents:
            # Tokenize corpus for BM25 (simple alphanumeric split)
            tokenized_corpus = [re.findall(r'\w+', doc.lower()) for doc in documents]
            bm25 = BM25Okapi(tokenized_corpus)
            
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

    # 4. NVIDIA Reranking
    if use_rerank and top_candidates:
        try:
            # Restrict candidates to top 20 for API performance
            rerank_candidates = top_candidates[:20]
            
            reranker = NVIDIARerank(model=rerank_model, top_n=top_n, api_key=NVIDIA_RERANK_API_KEY)
            reranked_docs = rerank_with_retry(reranker, query, rerank_candidates)
            
            results = []
            for doc in reranked_docs:
                score = getattr(doc, "relevance_score", doc.metadata.get("relevance_score", 0.0))
                results.append((doc, float(score)))
            return results
        except Exception as e:
            print(f"NVIDIA Reranking failed, falling back to RRF: {str(e)}")

    # Fallback to pure RRF top_n
    results = []
    for doc in top_candidates[:top_n]:
        score = rrf_scores[doc.page_content]
        results.append((doc, score))
    return results

def query_llm_with_context(query: str, context: str, model_name: str = "meta/llama-3.3-70b-instruct"):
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

