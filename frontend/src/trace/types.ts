export type StageStatus = 'running' | 'completed' | 'skipped' | 'error' | 'not_recorded';

export interface TraceEvent {
  seq: number;
  event_id: string;
  parent_id?: string | null;
  name: string;
  status: StageStatus;
  timing?: { duration_ms?: number | null };
  detail?: string | null;
}

export interface CandidateTrace {
  chunk_id: string;
  score: number;
  rank: number;
  contributions?: Record<string, number> | null;
}

export interface SourceTrace {
  requested: number;
  actual: number;
  hits: CandidateTrace[];
}

export interface FilterTrace {
  kept: number;
  removed: number;
  removed_ids: string[];
  post_filter_ranks: CandidateTrace[];
}

export interface SubqueryTrace {
  subquery_id: string;
  text: string;
  dense?: SourceTrace | null;
  bm25?: SourceTrace | null;
  dense_filter?: FilterTrace | null;
  bm25_filter?: FilterTrace | null;
  fused_full?: CandidateTrace[] | null;
  fused_selected?: CandidateTrace[] | null;
  timing?: { duration_ms?: number | null };
}

export interface RerankTrace {
  enabled: boolean;
  device?: string | null;
  dtype?: string | null;
  input: CandidateTrace[];
  scores: CandidateTrace[];
  sorted_full: CandidateTrace[];
  selected: CandidateTrace[];
  timing?: { duration_ms?: number | null };
}

export interface AttemptTrace {
  attempt_id: string;
  attempt: number;
  reason: 'initial' | 'retry';
  requested_candidates: number;
  subqueries: SubqueryTrace[];
  dedup_kept: number;
  dedup_dropped: number;
  dedup_dropped_ids: string[];
  rerank?: RerankTrace | null;
  sufficiency?: number | null;
  titles?: string[] | null;
  threshold?: number | null;
  retry_triggered?: boolean | null;
  retry_new_candidates?: string[] | null;
  final_evidence: CandidateTrace[];
  timing?: { duration_ms?: number | null };
}

export interface ModelCallTrace {
  call_id: string;
  parent_id?: string | null;
  kind: 'initial_generation' | 'tool_continuation' | 'verification' | 'repair' | 'other';
  model_id?: string | null;
  revision?: string | null;
  tokenizer?: string | null;
  messages: Array<{ role: string; content: string }>;
  sampling?: Record<string, number> | null;
  max_new_tokens?: number | null;
  adapter_available?: boolean | null;
  adapter_requested?: boolean | null;
  adapter_active?: boolean | null;
  raw_output?: string | null;
  parse_mode?: string | null;
  parsed?: Record<string, unknown> | null;
  prompt_tokens?: number | null;
  completion_tokens?: number | null;
  timing?: { duration_ms?: number | null };
  truncated?: boolean;
  original_chars?: number | null;
  stored_chars?: number | null;
}

export interface ToolCallTrace {
  tool: string;
  arguments: Record<string, unknown>;
  trigger?: string | null;
  authorized?: boolean | null;
  ok?: boolean | null;
  elapsed_ms?: number | null;
  error?: string | null;
  data?: Record<string, unknown> | null;
  message?: string | null;
}

export interface VerificationAttemptTrace {
  attempt_id: string;
  parent_id?: string | null;
  attempt: number;
  model_call_id?: string | null;
  candidate_call_id?: string | null;
  candidate_answer?: string | null;
  raw_verdict?: string | null;
  parse_mode?: string | null;
  verdict?: Record<string, unknown> | null;
  temporal?: Record<string, unknown> | null;
  tool_consistent?: boolean | null;
  decision?: string | null;
  repair_index?: number | null;
}

export interface CitationRef {
  chunk_id: string;
  doc_id?: string | null;
  char_start?: number | null;
  char_end?: number | null;
}

export interface CitationsDetail {
  retrieved: CitationRef[];
  model: CitationRef[];
  display_fallback: CitationRef[];
}

export interface ExecutionTrace {
  trace_version: string;
  trace_id: string;
  complete: boolean;
  instrumentation_errors?: string[];
  events: TraceEvent[];
  planner?: Record<string, unknown> | null;
  attempts: AttemptTrace[];
  generation_calls: ModelCallTrace[];
  verification_attempts?: VerificationAttemptTrace[] | null;
  tool_calls?: ToolCallTrace[] | null;
  citations_detail?: CitationsDetail | null;
  citations?: CitationRef[] | null;
  resources?: Record<string, number | string | null> | null;
  resource_samples?: Array<Record<string, number | string | null>> | null;
  boundary_timing?: Record<string, unknown> | null;
  run_timing?: Record<string, number> | null;
  run_id?: string | null;
  query_id?: string | null;
  variant: string;
  canonical: boolean;
  effective_config: Record<string, unknown>;
  status: 'ok' | 'abstained' | 'error';
  stages?: Array<{ name: string; status: StageStatus; detail?: string | null }> | null;
  retrieval?: {
    mode?: string | null;
    strategy?: string | null;
    sufficiency?: number | null;
    retried?: boolean | null;
    filters?: Record<string, unknown> | null;
  } | null;
  temporal?: Record<string, unknown> | null;
  authorization?: Record<string, number | boolean> | null;
  answer?: {
    text?: string | null;
    abstained?: boolean | null;
    prompt_tokens?: number | null;
    completion_tokens?: number | null;
    verified?: boolean | null;
    repairs?: number | null;
  } | null;
  error?: string | null;
}

export interface ParsedTrace {
  trace: ExecutionTrace;
  warnings: string[];
}

export interface TraceImporttResult {
  traces: ParsedTrace[];
  errors: string[];
  source: string;
}
