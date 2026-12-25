export interface CitationItem {
  citation_id: number;
  doc_code: string;
  doc_title: string;
  doc_category: string;
  section_title: string;
  parent_id: number;
  child_id: number;
  child_snippet: string;
  parent_content: string;
  vector_rank: number | null;
  vector_score: number | null;
  bm25_rank: number | null;
  bm25_score: number | null;
  rrf_score: number;
  rerank_score: number;
}

export interface RiskCheckTrace {
  blocked: boolean;
  stage: string;
  risk_category: string | null;
  matched_rules: string[];
  bert_probability: number;
  bert_label: string;
  reason: string;
}

export interface FaqCheckTrace {
  hit: boolean;
  candidate_faq_code: string | null;
  candidate_question: string | null;
  bm25_score: number;
  semantic_score: number;
  query_slots: Record<string, string[]>;
  faq_slots: Record<string, string[]>;
  slot_passed: boolean;
  slot_reason: string;
  reject_reason: string | null;
}

export interface QueryRewriteTrace {
  original_query: string;
  rewritten_query: string;
  expanded_terms: string[];
  preserved_constraints: string[];
  rewrite_mode: string;
  rerank_uses_original: boolean;
}

export interface ClaimCheckItem {
  claim: string;
  supported: boolean;
  support_score: number;
  matched_citation: number | null;
}

export interface ChatResponse {
  query: string;
  answer: string;
  decision: 'FAQ_FAST_PATH' | 'HIGH_CONFIDENCE' | 'CONSERVATIVE' | 'REFUSE';
  decision_label: string;
  confidence: number;
  cache_hit: boolean;
  generation_mode: string;
  latency_ms: number;
  citations: CitationItem[];
  risk_trace: RiskCheckTrace;
  faq_trace: FaqCheckTrace;
  rewrite_trace: QueryRewriteTrace;
  claims: ClaimCheckItem[];
  fact_support_rate: number;
}

export interface SystemStatus {
  app_name: string;
  ready: boolean;
  phase: string;
  message: string;
  database: {
    engine: string;
    pgvector_version: string;
    pg_search_version: string;
    bm25_mode: string;
  };
  redis: {
    connected: boolean;
    cache_hits: number;
    cache_misses: number;
    cached_keys: number;
  };
  models: Record<string, { model: string; state: string; dim?: number; macro_f1?: number | null; quantized?: boolean }>;
  bert_eval_metrics: Record<string, unknown>;
  ragas: { available: boolean; version: string };
  llm: { mode: string; model: string; configured: boolean };
  stats: {
    documents: number;
    parent_chunks: number;
    child_chunks: number;
    faqs: number;
    qa_logs: number;
    eval_runs: number;
  };
  chunking: { parent_size: number; child_size: number; rrf_k: number };
  benchmarks: { rag_eval_size: number; intent_eval_size: number; faq_ablation_size: number };
}

export interface DocSummary {
  id: number;
  doc_code: string;
  title: string;
  category: string;
  source_file: string;
  char_count: number;
  parent_count: number;
  child_count: number;
  created_at: string;
}

export interface ParentChunkDetail {
  id: number;
  section_title: string;
  chunk_index: number;
  content: string;
  char_count: number;
  children: Array<{
    id: number;
    section_title: string;
    chunk_index: number;
    content: string;
    bm25_tokens: string;
    char_count: number;
  }>;
}

export interface FaqItem {
  id: number;
  faq_code: string;
  category: string;
  question: string;
  answer: string;
  slots: Record<string, string[]>;
}

export interface EvalRunRecord {
  id: number;
  run_type: string;
  status: 'running' | 'completed' | 'failed';
  total_items: number;
  completed_items: number;
  summary: Record<string, any>;
  details?: Array<Record<string, any>>;
  created_at: string;
  completed_at: string | null;
}

export interface RuntimeConfigResponse {
  llm_api_base: string;
  llm_api_key: string;
  llm_api_key_masked: string;
  has_llm_api_key: boolean;
  llm_model: string;
  high_confidence_threshold: number;
  conservative_threshold: number;
  faq_semantic_threshold: number;
  faq_bm25_threshold: number;
  risk_bert_threshold: number;
  enable_query_rewrite: boolean;
  enable_faq_fastpath: boolean;
  enable_risk_guard: boolean;
  enable_redis_cache: boolean;
}

export interface StreamStatusPayload {
  stage: string;
  label: string;
  customer_label: string;
  decision?: ChatResponse['decision'];
  decision_label?: string;
}

export interface ChatStreamHandlers {
  onStatus?: (payload: StreamStatusPayload) => void;
  onDelta?: (delta: string, generationMode: string) => void;
  onDone?: (resp: ChatResponse) => void;
}

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  if (!res.ok) {
    let detail = `请求失败 (HTTP ${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

async function apiChatStream(
  query: string,
  sessionId: string,
  useCache: boolean,
  handlers: ChatStreamHandlers,
): Promise<ChatResponse> {
  const res = await fetch('/api/chat/stream', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
    },
    body: JSON.stringify({ query, session_id: sessionId, use_cache: useCache }),
  });

  if (!res.ok) {
    let detail = `请求失败 (HTTP ${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      // ignore
    }
    throw new Error(detail);
  }

  if (!res.body) {
    throw new Error('浏览器不支持流式读取响应');
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';
  let finalResp: ChatResponse | null = null;

  const dispatchFrame = (rawFrame: string) => {
    const trimmed = rawFrame.trim();
    if (!trimmed) return;
    let eventName = 'message';
    const dataLines: string[] = [];

    for (const line of trimmed.split(/\r?\n/)) {
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trim());
      }
    }

    if (!dataLines.length) return;
    const rawData = dataLines.join('\n');
    let parsed: any;
    try {
      parsed = JSON.parse(rawData);
    } catch {
      return;
    }

    if (eventName === 'status') {
      handlers.onStatus?.(parsed as StreamStatusPayload);
    } else if (eventName === 'delta') {
      if (typeof parsed.delta === 'string' && parsed.delta.length > 0) {
        handlers.onDelta?.(parsed.delta, String(parsed.generation_mode || 'llm_rag'));
      }
    } else if (eventName === 'done') {
      finalResp = parsed as ChatResponse;
      handlers.onDone?.(finalResp);
    } else if (eventName === 'error') {
      throw new Error(String(parsed?.detail || '流式回答中断，请重试'));
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (value) {
      buffer += decoder.decode(value, { stream: !done });
    } else if (done) {
      buffer += decoder.decode();
    }

    let boundary = buffer.search(/\r?\n\r?\n/);
    while (boundary !== -1) {
      const frame = buffer.slice(0, boundary);
      const sepMatch = buffer.slice(boundary).match(/^\r?\n\r?\n/);
      buffer = buffer.slice(boundary + (sepMatch ? sepMatch[0].length : 2));
      dispatchFrame(frame);
      boundary = buffer.search(/\r?\n\r?\n/);
    }

    if (done) {
      if (buffer.trim()) {
        dispatchFrame(buffer);
      }
      break;
    }
  }

  if (!finalResp) {
    throw new Error('流式连接提前结束，未收到完整回复');
  }
  return finalResp;
}

export const api = {
  getStatus: () => apiFetch<SystemStatus>('/api/system/status'),
  chat: (query: string, sessionId: string, useCache = true) =>
    apiFetch<ChatResponse>('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query, session_id: sessionId, use_cache: useCache }),
    }),
  chatStream: (
    query: string,
    sessionId: string,
    useCache: boolean,
    handlers: ChatStreamHandlers,
  ) => apiChatStream(query, sessionId, useCache, handlers),
  listDocuments: () => apiFetch<{ documents: DocSummary[] }>('/api/documents'),
  getDocChunks: (docId: number) =>
    apiFetch<{ document: DocSummary & { content: string }; parents: ParentChunkDetail[] }>(
      `/api/documents/${docId}/chunks`,
    ),
  createDocument: (payload: { title: string; category: string; content: string }) =>
    apiFetch<DocSummary>('/api/documents', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  uploadDocument: (file: File, title: string, category: string) => {
    const fd = new FormData();
    fd.append('file', file);
    if (title) fd.append('title', title);
    fd.append('category', category);
    return apiFetch<DocSummary>('/api/documents/upload', { method: 'POST', body: fd });
  },
  deleteDocument: (docId: number) =>
    apiFetch<{ deleted: boolean }>(`/api/documents/${docId}`, { method: 'DELETE' }),
  listFaqs: (category?: string, q?: string) => {
    const params = new URLSearchParams();
    if (category && category !== '全部') params.set('category', category);
    if (q) params.set('q', q);
    const qs = params.toString();
    return apiFetch<{ total: number; categories: Array<{ category: string; cnt: number }>; faqs: FaqItem[] }>(
      `/api/faqs${qs ? `?${qs}` : ''}`,
    );
  },
  createFaq: (payload: { category: string; question: string; answer: string }) =>
    apiFetch<FaqItem>('/api/faqs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  deleteFaq: (faqId: number) =>
    apiFetch<{ deleted: boolean }>(`/api/faqs/${faqId}`, { method: 'DELETE' }),
  getBenchmark: () => apiFetch<Record<string, any>>('/api/eval/benchmark'),
  startEval: (mode: 'quick' | 'full' | 'intent_135' | 'faq_ablation') =>
    apiFetch<{ run_id: number; mode: string; total_items: number; status: string }>('/api/eval/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode }),
    }),
  listEvalRuns: () => apiFetch<{ runs: EvalRunRecord[] }>('/api/eval/runs'),
  getEvalRun: (runId: number) => apiFetch<EvalRunRecord>(`/api/eval/runs/${runId}`),
  getConfig: () => apiFetch<RuntimeConfigResponse>('/api/config'),
  updateConfig: (payload: Record<string, unknown>) =>
    apiFetch<RuntimeConfigResponse>('/api/config', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  clearCache: () => apiFetch<{ cleared_keys: number }>('/api/cache/clear', { method: 'POST' }),
};
