import type {
  Citation,
  HealthInfo,
  Message,
  Settings,
  TemporalCheck,
  ToolCallTrace,
  VerificationReport,
} from '../types';
import type { ExecutionTrace } from '../trace/types';

interface ChatPayload {
  message: Message;
  trace?: ExecutionTrace | null;
}

export interface ChunkDetail {
  chunk_id: string;
  doc_id: string;
  text: string;
  heading_path: string[];
  char_start: number;
  char_end: number;
  url: string;
}

export interface AssistantAnswer {
  text: string;
  trace?: ExecutionTrace | null;
  citations: Citation[];
  toolCalls: ToolCallTrace[];
  authorization?: Record<string, number | boolean>;
  temporal?: TemporalCheck;
  verification?: VerificationReport;
}

/** Read the active ladder variant and its capabilities. */
export async function getHealth(): Promise<HealthInfo> {
  const response = await fetch('/api/health');
  if (!response.ok) {
    throw new Error(`API ${response.status}`);
  }
  return (await response.json()) as HealthInfo;
}

/** Send one question to the FastAPI backend through the Vite proxy. */
export async function askApi(
  text: string,
  settings: Settings,
  options: { includeTrace?: boolean; signal?: AbortSignal } = {},
): Promise<AssistantAnswer> {
  const { traceEnabled: _traceEnabled, ...apiSettings } = settings;
  const response = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      message: text,
      settings: apiSettings,
      include_trace: Boolean(options.includeTrace),
    }),
    signal: options.signal,
  });

  if (!response.ok) {
    throw new Error(`API ${response.status}`);
  }

  const payload = (await response.json()) as ChatPayload;
  return {
    text: payload.message.text,
    trace: payload.trace ?? null,
    citations: payload.message.citations ?? [],
    toolCalls: payload.message.toolCalls ?? [],
    authorization: payload.message.authorization,
    temporal: payload.message.temporal,
    verification: payload.message.verification,
  };
}


const chunkCache = new Map<string, ChunkDetail>();

export async function getChunks(
  ids: string[],
  snapshot: string,
  strategy: string,
  indexVersion: string,
): Promise<{ items: ChunkDetail[]; missing: string[] }> {
  const unique = [...new Set(ids)].slice(0, 50);
  if (unique.length === 0) return { items: [], missing: [] };
  const key = `${snapshot}|${strategy}|${indexVersion}|${unique.sort().join(',')}`;
  const cached = unique.map((id) => chunkCache.get(`${snapshot}|${indexVersion}|${id}`));
  if (cached.every(Boolean)) {
    return { items: cached.filter(Boolean) as ChunkDetail[], missing: [] };
  }
  const params = new URLSearchParams({
    ids: unique.join(','),
    snapshot,
    strategy,
    index_version: indexVersion,
  });
  const response = await fetch(`/api/chunks?${params.toString()}`);
  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    throw new Error(detail.detail ?? `API ${response.status}`);
  }
  const payload = (await response.json()) as {
    items: ChunkDetail[];
    missing: string[];
  };
  payload.items.forEach((item) =>
    chunkCache.set(`${snapshot}|${indexVersion}|${item.chunk_id}`, item),
  );
  void key;
  return payload;
}
