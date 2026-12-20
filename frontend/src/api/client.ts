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
const CHUNK_BATCH = 50;

function chunkKey(snapshot: string, strategy: string, indexVersion: string, id: string) {
  return `${snapshot}|${strategy}|${indexVersion}|${id}`;
}

export interface ChunkLookup {
  items: ChunkDetail[];
  missing: string[];
  requested: number;
  batches: number;
}

/**
 * Resolve immutable chunk IDs against one exact snapshot identity.
 *
 * The caller supplies snapshot, strategy, and index version from the trace, so
 * passages are never guessed. Requests are batched in groups of 50, and the
 * server response identity must match the request.
 */
export async function getChunks(
  ids: string[],
  snapshot: string,
  strategy: string,
  indexVersion: string,
): Promise<ChunkLookup> {
  if (!snapshot || !strategy || !indexVersion) {
    throw new Error('identitas corpus (snapshot, strategy, index version) tidak lengkap');
  }
  const unique = [...new Set(ids.filter(Boolean))];
  if (unique.length === 0) {
    return { items: [], missing: [], requested: 0, batches: 0 };
  }

  const missing: string[] = [];
  const found: ChunkDetail[] = [];
  const pending: string[] = [];
  unique.forEach((id) => {
    const cached = chunkCache.get(chunkKey(snapshot, strategy, indexVersion, id));
    if (cached) found.push(cached);
    else pending.push(id);
  });

  const batches = Math.ceil(pending.length / CHUNK_BATCH);
  for (let start = 0; start < pending.length; start += CHUNK_BATCH) {
    const batch = pending.slice(start, start + CHUNK_BATCH);
    const params = new URLSearchParams({
      ids: batch.join(','),
      snapshot,
      strategy,
      index_version: indexVersion,
    });
    const response = await fetch(`/api/chunks?${params.toString()}`);
    if (!response.ok) {
      const detail = (await response.json().catch(() => ({}))) as { detail?: string };
      throw new Error(detail.detail ?? `API ${response.status}`);
    }
    const payload = (await response.json()) as {
      snapshot: string;
      strategy: string;
      index_version: string;
      items: ChunkDetail[];
      missing: string[];
    };
    if (
      payload.snapshot !== snapshot ||
      payload.strategy !== strategy ||
      payload.index_version !== indexVersion
    ) {
      throw new Error(
        `identitas chunk berubah: ${payload.snapshot}/${payload.strategy}/${payload.index_version}`,
      );
    }
    payload.items.forEach((item) => {
      chunkCache.set(chunkKey(snapshot, strategy, indexVersion, item.chunk_id), item);
      found.push(item);
    });
    missing.push(...payload.missing);
  }

  return { items: found, missing, requested: unique.length, batches };
}

export function clearChunkCache(): void {
  chunkCache.clear();
}
