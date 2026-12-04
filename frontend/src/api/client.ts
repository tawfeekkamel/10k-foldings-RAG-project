import type {
  AgentStep,
  ConversationDetail,
  ConversationSummary,
  HealthResponse,
  IndexResponse,
  JobStatus,
  RagConfig,
  StatusResponse,
  StreamMetadata,
} from '../types/rag';

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'
).replace(/\/+$/, '');

const METADATA_MARKER = '\n\n__METADATA__\n';

function buildHeaders(apiKey?: string, json = false): HeadersInit {
  const headers: Record<string, string> = {};
  if (json) {
    headers['Content-Type'] = 'application/json';
  }
  if (apiKey && apiKey.trim()) {
    headers['X-API-Key'] = apiKey.trim();
  }
  return headers;
}

async function parseErrorDetail(res: Response): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === 'string') return data.detail;
    return JSON.stringify(data);
  } catch {
    return `${res.status} ${res.statusText}`;
  }
}

export async function checkHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE_URL}/health`, {
    method: 'GET',
    signal: AbortSignal.timeout(5000),
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return res.json();
}

export async function getStatus(apiKey?: string): Promise<StatusResponse> {
  const res = await fetch(`${API_BASE_URL}/status`, {
    method: 'GET',
    headers: buildHeaders(apiKey),
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return res.json();
}

export async function uploadFiling(params: {
  file: File;
  sector: string;
  company: string;
  year: number;
  force: boolean;
  apiKey?: string;
}): Promise<IndexResponse> {
  const formData = new FormData();
  formData.append('file', params.file);
  formData.append('sector', params.sector.trim());
  formData.append('company', params.company.trim());
  formData.append('year', String(params.year));
  formData.append('force', String(params.force));

  const res = await fetch(`${API_BASE_URL}/index`, {
    method: 'POST',
    headers: buildHeaders(params.apiKey),
    body: formData,
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return res.json();
}

export async function getJobStatus(jobId: string, apiKey?: string): Promise<JobStatus> {
  const res = await fetch(`${API_BASE_URL}/jobs/${encodeURIComponent(jobId)}`, {
    method: 'GET',
    headers: buildHeaders(apiKey),
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return res.json();
}

export async function listConversations(apiKey?: string): Promise<ConversationSummary[]> {
  const res = await fetch(`${API_BASE_URL}/conversations`, {
    method: 'GET',
    headers: buildHeaders(apiKey),
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  const data = (await res.json()) as { conversations: ConversationSummary[] };
  return data.conversations ?? [];
}

export async function createConversation(
  title = 'New Chat',
  apiKey?: string
): Promise<ConversationSummary> {
  const res = await fetch(`${API_BASE_URL}/conversations`, {
    method: 'POST',
    headers: buildHeaders(apiKey, true),
    body: JSON.stringify({ title }),
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return res.json();
}

export async function getConversation(
  conversationId: string,
  apiKey?: string
): Promise<ConversationDetail> {
  const res = await fetch(`${API_BASE_URL}/conversations/${encodeURIComponent(conversationId)}`, {
    method: 'GET',
    headers: buildHeaders(apiKey),
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return res.json();
}

export async function renameConversation(
  conversationId: string,
  title: string,
  apiKey?: string
): Promise<ConversationSummary> {
  const res = await fetch(`${API_BASE_URL}/conversations/${encodeURIComponent(conversationId)}`, {
    method: 'PATCH',
    headers: buildHeaders(apiKey, true),
    body: JSON.stringify({ title }),
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return res.json();
}

export async function deleteConversation(
  conversationId: string,
  apiKey?: string
): Promise<void> {
  const res = await fetch(`${API_BASE_URL}/conversations/${encodeURIComponent(conversationId)}`, {
    method: 'DELETE',
    headers: buildHeaders(apiKey),
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
}

/**
 * Parses raw accumulated visible text (everything before `\n\n__METADATA__\n`)
 * into structured AgentStep items and clean Markdown answer prose.
 */
const PROTOCOL_LINE_PREFIX = /^(?:🔍|✅|❌|⚠️|🧠)/;

export function parseAgentStreamText(
  rawText: string,
  isFinal = false
): {
  steps: AgentStep[];
  thinking: string;
  answer: string;
} {
  const steps: AgentStep[] = [];
  const thinkingParts: string[] = [];
  const answerLines: string[] = [];

  const lines = rawText.split('\n');
  let stepCounter = 0;

  for (let idx = 0; idx < lines.length; idx += 1) {
    const line = lines[idx];
    const trimmed = line.trim();
    const isLastLine = idx === lines.length - 1;

    // Match: 🧠 *[Thinking: "<json>"]*
    const thinkMatch = trimmed.match(/^🧠\s*\*\[Thinking:\s*(.+)\]\*$/);
    if (thinkMatch) {
      try {
        const decoded = JSON.parse(thinkMatch[1]);
        if (typeof decoded === 'string') {
          thinkingParts.push(decoded);
        }
      } catch {
        thinkingParts.push(thinkMatch[1]);
      }
      continue;
    }

    // Match: 🔍 *[LLM decided to search: '<label>']*
    const searchMatch = trimmed.match(/^🔍\s*\*\[LLM decided to search:\s*'(.+)'\]\*$/);
    if (searchMatch) {
      const label = searchMatch[1];
      const companyMatch = label.match(/^(.*)\s+\(([^()]+)\)$/);
      stepCounter += 1;
      steps.push({
        id: `step-${stepCounter}`,
        query: companyMatch ? companyMatch[1].trim() : label.trim(),
        company: companyMatch ? companyMatch[2].trim() : undefined,
        status: 'searching',
      });
      continue;
    }

    // Match: ✅ *[Search completed. Tool processed results]*
    if (/^✅\s*\*\[Search completed.*\]\*$/.test(trimmed)) {
      const active = [...steps].reverse().find((s) => s.status === 'searching');
      if (active) {
        active.status = 'completed';
      }
      continue;
    }

    // Match: ❌ *[Search failed: ...]*
    const failMatch = trimmed.match(/^❌\s*\*\[Search failed:\s*(.+)\]\*$/);
    if (failMatch) {
      const active = [...steps].reverse().find((s) => s.status === 'searching');
      if (active) {
        active.status = 'failed';
        active.detail = failMatch[1].trim();
      } else {
        stepCounter += 1;
        steps.push({
          id: `step-${stepCounter}`,
          query: 'Search failed',
          status: 'failed',
          detail: failMatch[1].trim(),
        });
      }
      continue;
    }

    // Match: ❌ *[Error: ...]*
    const errMatch = trimmed.match(/^❌\s*\*\[Error:\s*(.+)\]\*$/);
    if (errMatch) {
      stepCounter += 1;
      steps.push({
        id: `step-${stepCounter}`,
        query: 'Configuration error',
        status: 'failed',
        detail: errMatch[1].trim(),
      });
      continue;
    }

    // Match: ⚠️ *[Agent reached maximum search iterations...]*
    const warnMatch = trimmed.match(/^⚠️\s*\*\[(.+)\]\*$/);
    if (warnMatch) {
      stepCounter += 1;
      steps.push({
        id: `step-${stepCounter}`,
        query: warnMatch[1].trim(),
        status: 'warning',
      });
      continue;
    }

    // Hold back incomplete protocol lines while streaming so raw markers never flash in the chat body
    if (!isFinal && isLastLine && PROTOCOL_LINE_PREFIX.test(trimmed)) {
      continue;
    }

    answerLines.push(line);
  }

  const answer = answerLines.join('\n').replace(/^\s+/, '');
  const thinking = thinkingParts.join('').trim();
  return { steps, thinking, answer };
}

export interface StreamChatCallbacks {
  onUpdate: (payload: { steps: AgentStep[]; thinking: string; answer: string }) => void;
  onMetadata: (metadata: StreamMetadata) => void;
}

export async function streamChat(
  params: {
    query: string;
    history: Array<{ role: 'user' | 'assistant'; content: string }>;
    config: RagConfig;
    conversationId?: string;
    signal?: AbortSignal;
  },
  callbacks: StreamChatCallbacks
): Promise<{ steps: AgentStep[]; thinking: string; answer: string; metadata?: StreamMetadata }> {
  const { query, history, config, conversationId, signal } = params;

  const res = await fetch(`${API_BASE_URL}/chat`, {
    method: 'POST',
    headers: buildHeaders(config.backend_api_key, true),
    signal,
    body: JSON.stringify({
      query,
      context: '',
      k_semantic: config.k_semantic,
      k_bm25: config.k_bm25,
      top_n: config.top_n,
      rrf_k: config.rrf_k,
      use_rerank: config.use_rerank,
      rerank_model: config.rerank_model,
      expand_neighbors: config.expand_neighbors,
      llm_provider: config.llm_provider,
      model_name: config.model_name,
      google_api_key: config.google_api_key,
      history,
      conversation_id: conversationId ?? null,
    }),
  });

  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }

  if (!res.body) {
    throw new Error('Streaming response body is unavailable.');
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder('utf-8');

  // Chunk-safe streaming state:
  // We keep a rolling tail buffer equal to `METADATA_MARKER.length` while we haven't seen
  // the marker yet, so even if `\n\n__METADATA__\n` is split across two or more network chunks,
  // it is never rendered as visible prose and never truncated.
  let visibleBuffer = '';
  let pendingBuffer = '';
  let metadataRaw = '';
  let foundMetadata = false;

  const emitVisible = () => {
    const parsed = parseAgentStreamText(visibleBuffer);
    callbacks.onUpdate(parsed);
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    const chunk = decoder.decode(value, { stream: true });

    if (foundMetadata) {
      metadataRaw += chunk;
      continue;
    }

    pendingBuffer += chunk;
    const markerIndex = pendingBuffer.indexOf(METADATA_MARKER);

    if (markerIndex !== -1) {
      visibleBuffer += pendingBuffer.slice(0, markerIndex);
      metadataRaw += pendingBuffer.slice(markerIndex + METADATA_MARKER.length);
      pendingBuffer = '';
      foundMetadata = true;
      emitVisible();
    } else if (pendingBuffer.length > METADATA_MARKER.length) {
      const safeEnd = pendingBuffer.length - METADATA_MARKER.length;
      visibleBuffer += pendingBuffer.slice(0, safeEnd);
      pendingBuffer = pendingBuffer.slice(safeEnd);
      emitVisible();
    }
  }

  // Flush final UTF-8 decoder bytes
  const tail = decoder.decode();
  if (tail) {
    if (foundMetadata) {
      metadataRaw += tail;
    } else {
      pendingBuffer += tail;
    }
  }

  // Final check on any remaining pendingBuffer
  if (!foundMetadata && pendingBuffer) {
    const markerIndex = pendingBuffer.indexOf(METADATA_MARKER);
    if (markerIndex !== -1) {
      visibleBuffer += pendingBuffer.slice(0, markerIndex);
      metadataRaw += pendingBuffer.slice(markerIndex + METADATA_MARKER.length);
      foundMetadata = true;
    } else {
      visibleBuffer += pendingBuffer;
    }
  }

  const finalParsed = parseAgentStreamText(visibleBuffer, true);
  callbacks.onUpdate(finalParsed);

  let metadata: StreamMetadata | undefined;
  if (foundMetadata && metadataRaw.trim()) {
    try {
      metadata = JSON.parse(metadataRaw.trim()) as StreamMetadata;
      callbacks.onMetadata(metadata);
    } catch (err) {
      console.warn('Failed to parse trailing __METADATA__ JSON:', err);
    }
  }

  return {
    steps: finalParsed.steps,
    thinking: finalParsed.thinking,
    answer: finalParsed.answer,
    metadata,
  };
}
