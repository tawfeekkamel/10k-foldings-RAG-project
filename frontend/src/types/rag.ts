export type LLMProvider = 'Google' | 'NVIDIA';

export type RerankModel =
  | 'cross-encoder/ms-marco-MiniLM-L-6-v2'
  | 'nvidia/llama-nemotron-rerank-vl-1b-v2';

export interface RagConfig {
  llm_provider: LLMProvider;
  model_name: string;
  google_api_key: string;
  backend_api_key: string;
  k_semantic: number;
  k_bm25: number;
  top_n: number;
  rrf_k: number;
  expand_neighbors: number;
  use_rerank: boolean;
  rerank_model: RerankModel;
}

export const PROVIDER_MODELS: Record<LLMProvider, { value: string; label: string }[]> = {
  Google: [
    { value: 'gemma-4-26b-a4b-it', label: 'Gemma 4 26B A4B' },
    { value: 'gemma-4-31b-it', label: 'Gemma 4 31B' },
  ],
  NVIDIA: [
    { value: 'nvidia/nemotron-3.5-lightning-30b-a3b', label: 'Nemotron 3.5 Lightning 30B' },
    { value: 'nvidia/nemotron-3-ultra-550b-a55b', label: 'Nemotron 3 Ultra 550B' },
    { value: 'mistralai/mistral-large-4-1t-a52b', label: 'Mistral Large 4 1T' },
  ],
};

export const RERANK_MODELS: { value: RerankModel; label: string }[] = [
  { value: 'cross-encoder/ms-marco-MiniLM-L-6-v2', label: 'MiniLM L-6 v2 (Local)' },
  { value: 'nvidia/llama-nemotron-rerank-vl-1b-v2', label: 'Nemotron Rerank VL 1B (NVIDIA)' },
];

export const DEFAULT_RAG_CONFIG: RagConfig = {
  llm_provider: 'Google',
  model_name: 'gemma-4-26b-a4b-it',
  google_api_key: '',
  backend_api_key: '',
  k_semantic: 25,
  k_bm25: 25,
  top_n: 5,
  rrf_k: 60,
  expand_neighbors: 1,
  use_rerank: true,
  rerank_model: 'cross-encoder/ms-marco-MiniLM-L-6-v2',
};

export interface AgentStep {
  id: string;
  query: string;
  company?: string;
  status: 'searching' | 'completed' | 'failed' | 'warning';
  detail?: string;
}

export interface SourceCitation {
  company: string;
  year: number | string;
  context: string;
  content: string;
}

export interface ToolCallRecord {
  query: string;
  company: string;
}

export interface StreamMetadata {
  sources: SourceCitation[];
  tool_calls: ToolCallRecord[];
  retrieve_s: number;
  total_s: number;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  thinking?: string;
  steps?: AgentStep[];
  metadata?: StreamMetadata;
  isStreaming?: boolean;
  error?: string;
  timestamp: number;
}

export interface HealthResponse {
  status: string;
  version?: string;
}

export interface StatusResponse {
  total_chunks: number;
  companies: Record<string, number>;
  sectors: Record<string, string[]>;
}

export interface IndexResponse {
  status: 'queued' | 'duplicate';
  job_id: string | null;
  message: string;
}

export interface JobStatus {
  job_id: string;
  status: 'queued' | 'processing' | 'completed' | 'failed';
  sector: string;
  company: string;
  year: number;
  filename: string;
  chunks_created: number;
  error: string | null;
  elapsed_s: number;
}

export interface PerformanceRecord {
  id: string;
  query: string;
  provider: LLMProvider;
  model: string;
  retrieve_s: number;
  generate_s: number;
  total_s: number;
  searches: number;
  sources: number;
  est_tokens: number;
  timestamp: number;
}

export interface ConversationSummary {
  id: string;
  title: string;
  created_at: number;
  updated_at: number;
  message_count: number;
}

export interface ConversationDetail {
  id: string;
  title: string;
  created_at: number;
  updated_at: number;
  messages: ChatMessage[];
}

export type DrawerTab = 'knowledge' | 'performance' | 'config';
export type ThemeMode = 'light' | 'dark';
