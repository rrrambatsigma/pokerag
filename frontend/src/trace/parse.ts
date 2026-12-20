import type { ExecutionTrace, ParsedTrace, TraceImporttResult } from './types';

const MAX_BYTES = 20 * 1024 * 1024;
const STATUSES = new Set(['running', 'completed', 'skipped', 'error', 'not_recorded']);
const TRACE_STATUSES = new Set(['ok', 'abstained', 'error']);

function fail(source: string, detail: string): never {
  throw new Error(`${source}: ${detail}`);
}

function object(value: unknown, source: string): Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) fail(source, 'harus objek');
  return value as Record<string, unknown>;
}

function array(value: unknown, source: string): unknown[] {
  if (!Array.isArray(value)) fail(source, 'harus array');
  return value;
}

function text(value: unknown, source: string): string {
  if (typeof value !== 'string' || !value) fail(source, 'harus string tidak kosong');
  return value;
}

function number(value: unknown, source: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) fail(source, 'harus angka');
  return value;
}

function candidates(value: unknown, source: string, required?: boolean): void {
  if (value == null) {
    if (required) fail(source, 'harus array');
    return;
  }
  array(value, source).forEach((entry, index) => {
    const item = object(entry, `${source}[${index}]`);
    text(item.chunk_id, `${source}[${index}].chunk_id`);
    number(item.score, `${source}[${index}].score`);
    number(item.rank, `${source}[${index}].rank`);
    if (item.contributions != null) {
      const contributions = object(item.contributions, `${source}[${index}].contributions`);
      Object.entries(contributions).forEach(([name, score]) => {
        number(score, `${source}[${index}].contributions.${name}`);
      });
    }
  });
}

function sourceTrace(value: unknown, source: string): void {
  const item = object(value, source);
  number(item.requested, `${source}.requested`);
  number(item.actual, `${source}.actual`);
  candidates(item.hits, `${source}.hits`, true);
}

function filterTrace(value: unknown, source: string): void {
  const item = object(value, source);
  number(item.kept, `${source}.kept`);
  number(item.removed, `${source}.removed`);
  array(item.removed_ids, `${source}.removed_ids`).forEach((id, index) => {
    text(id, `${source}.removed_ids[${index}]`);
  });
  candidates(item.post_filter_ranks, `${source}.post_filter_ranks`);
}

function refs(value: unknown, source: string, required?: boolean): void {
  if (value == null) {
    if (required) fail(source, 'harus array');
    return;
  }
  array(value, source).forEach((entry, index) => {
    const item = object(entry, `${source}[${index}]`);
    text(item.chunk_id, `${source}[${index}].chunk_id`);
  });
}

export function validateTrace(value: unknown, source = 'trace'): ExecutionTrace {
  const trace = object(value, source);
  if (trace.trace_version !== 'v2') {
    fail(source, `schema ${String(trace.trace_version)} tidak didukung; hanya v2`);
  }
  text(trace.trace_id, `${source}.trace_id`);
  text(trace.variant, `${source}.variant`);
  if (typeof trace.complete !== 'boolean') fail(source, 'complete harus boolean');
  if (typeof trace.canonical !== 'boolean') fail(source, 'canonical harus boolean');
  if (typeof trace.status !== 'string' || !TRACE_STATUSES.has(trace.status)) {
    fail(source, 'status trace tidak dikenal');
  }
  object(trace.effective_config, `${source}.effective_config`);

  if (trace.instrumentation_errors != null) {
    array(trace.instrumentation_errors, `${source}.instrumentation_errors`).forEach(
      (item, index) => text(item, `${source}.instrumentation_errors[${index}]`),
    );
  }
  if (trace.citations_detail != null) {
    const detail = object(trace.citations_detail, `${source}.citations_detail`);
    for (const key of ['retrieved', 'model', 'display_fallback'] as const) {
      refs(detail[key], `${source}.citations_detail.${key}`, true);
    }
  }
  if (trace.citations != null) refs(trace.citations, `${source}.citations`);
  if (trace.retrieval != null) object(trace.retrieval, `${source}.retrieval`);
  if (trace.answer != null) {
    const answer = object(trace.answer, `${source}.answer`);
    if (answer.text != null && typeof answer.text !== 'string') {
      fail(source, 'answer.text harus string');
    }
    if (answer.abstained != null && typeof answer.abstained !== 'boolean') {
      fail(source, 'answer.abstained harus boolean');
    }
  }
  if (trace.stages != null) {
    array(trace.stages, `${source}.stages`).forEach((entry, index) => {
      const stage = object(entry, `${source}.stages[${index}]`);
      text(stage.name, `${source}.stages[${index}].name`);
      if (typeof stage.status !== 'string' || !STATUSES.has(stage.status)) {
        fail(source, `stages[${index}].status tidak valid`);
      }
    });
  }

  array(trace.events, `${source}.events`).forEach((entry, index) => {
    const event = object(entry, `${source}.events[${index}]`);
    number(event.seq, `${source}.events[${index}].seq`);
    text(event.event_id, `${source}.events[${index}].event_id`);
    text(event.name, `${source}.events[${index}].name`);
    if (typeof event.status !== 'string' || !STATUSES.has(event.status)) {
      fail(source, `events[${index}].status tidak valid`);
    }
    if (event.timing != null) object(event.timing, `${source}.events[${index}].timing`);
  });

  array(trace.attempts, `${source}.attempts`).forEach((entry, index) => {
    const attempt = object(entry, `${source}.attempts[${index}]`);
    text(attempt.attempt_id, `${source}.attempts[${index}].attempt_id`);
    number(attempt.attempt, `${source}.attempts[${index}].attempt`);
    if (attempt.reason !== 'initial' && attempt.reason !== 'retry') {
      fail(source, `attempts[${index}].reason tidak valid`);
    }
    number(attempt.requested_candidates, `${source}.attempts[${index}].requested_candidates`);
    number(attempt.dedup_kept, `${source}.attempts[${index}].dedup_kept`);
    number(attempt.dedup_dropped, `${source}.attempts[${index}].dedup_dropped`);
    if (attempt.sufficiency != null) number(attempt.sufficiency, `${source}.attempts[${index}].sufficiency`);
    array(attempt.subqueries, `${source}.attempts[${index}].subqueries`).forEach(
      (subEntry, subIndex) => {
        const sub = object(subEntry, `${source}.attempts[${index}].subqueries[${subIndex}]`);
        text(sub.subquery_id, `${source}.attempts[${index}].subqueries[${subIndex}].subquery_id`);
        text(sub.text, `${source}.attempts[${index}].subqueries[${subIndex}].text`);
        for (const key of ['dense', 'bm25'] as const) {
          if (sub[key] != null) {
            sourceTrace(sub[key], `${source}.attempts[${index}].subqueries[${subIndex}].${key}`);
          }
        }
        for (const key of ['dense_filter', 'bm25_filter'] as const) {
          if (sub[key] != null) {
            filterTrace(sub[key], `${source}.attempts[${index}].subqueries[${subIndex}].${key}`);
          }
        }
        for (const key of ['fused_full', 'fused_selected'] as const) {
          candidates(sub[key], `${source}.attempts[${index}].subqueries[${subIndex}].${key}`);
        }
      },
    );
    if (attempt.rerank != null) {
      const rerank = object(attempt.rerank, `${source}.attempts[${index}].rerank`);
      if (typeof rerank.enabled !== 'boolean') {
        fail(source, `attempts[${index}].rerank.enabled harus boolean`);
      }
      for (const key of ['input', 'scores', 'sorted_full', 'selected'] as const) {
        candidates(rerank[key], `${source}.attempts[${index}].rerank.${key}`, true);
      }
    }
    candidates(attempt.final_evidence, `${source}.attempts[${index}].final_evidence`, true);
  });

  array(trace.generation_calls, `${source}.generation_calls`).forEach((entry, index) => {
    const call = object(entry, `${source}.generation_calls[${index}]`);
    text(call.call_id, `${source}.generation_calls[${index}].call_id`);
    text(call.kind, `${source}.generation_calls[${index}].kind`);
    array(call.messages, `${source}.generation_calls[${index}].messages`).forEach(
      (message, messageIndex) => {
        const item = object(
          message,
          `${source}.generation_calls[${index}].messages[${messageIndex}]`,
        );
        text(item.role, `${source}.generation_calls[${index}].messages[${messageIndex}].role`);
        if (typeof item.content !== 'string') {
          fail(source, `generation_calls[${index}].messages[${messageIndex}].content harus string`);
        }
      },
    );
    if (call.parsed != null) object(call.parsed, `${source}.generation_calls[${index}].parsed`);
    if (call.sampling != null) object(call.sampling, `${source}.generation_calls[${index}].sampling`);
  });

  if (trace.verification_attempts != null) {
    array(trace.verification_attempts, `${source}.verification_attempts`).forEach(
      (entry, index) => {
        const attempt = object(entry, `${source}.verification_attempts[${index}]`);
        text(attempt.attempt_id, `${source}.verification_attempts[${index}].attempt_id`);
        number(attempt.attempt, `${source}.verification_attempts[${index}].attempt`);
      },
    );
  }
  if (trace.tool_calls != null) {
    array(trace.tool_calls, `${source}.tool_calls`).forEach((entry, index) => {
      const call = object(entry, `${source}.tool_calls[${index}]`);
      text(call.tool, `${source}.tool_calls[${index}].tool`);
      object(call.arguments, `${source}.tool_calls[${index}].arguments`);
    });
  }
  if (trace.resource_samples != null) {
    array(trace.resource_samples, `${source}.resource_samples`).forEach((entry, index) => {
      object(entry, `${source}.resource_samples[${index}]`);
    });
  }

  return trace as unknown as ExecutionTrace;
}

export function isExecutionTrace(value: unknown): value is ExecutionTrace {
  try {
    validateTrace(value);
    return true;
  } catch {
    return false;
  }
}

export function parseTrace(value: unknown, source = 'trace'): ParsedTrace {
  const trace = validateTrace(value, source);
  const warnings: string[] = [];
  if (!trace.complete) warnings.push('trace ditandai tidak lengkap');
  const instrumentation = trace.instrumentation_errors ?? [];
  if (instrumentation.length > 0) {
    warnings.push(`${instrumentation.length} error instrumentasi`);
  }
  if (trace.resource_samples == null) warnings.push('resource_samples tidak tersedia');
  if (trace.verification_attempts == null) warnings.push('verification_attempts tidak tersedia');
  if (trace.tool_calls == null) warnings.push('tool_calls tidak tersedia');
  if (trace.stages == null) warnings.push('stages tidak tersedia');
  if (trace.citations_detail == null) warnings.push('citations_detail tidak tersedia');
  if (trace.retrieval == null) warnings.push('retrieval summary tidak tersedia');
  if (trace.answer == null) warnings.push('answer tidak tersedia');
  return { trace, warnings };
}

export async function parseTraceFile(file: File): Promise<TraceImporttResult> {
  if (file.size > MAX_BYTES) {
    return {
      traces: [],
      errors: [`berkas terlalu besar (${file.size} bytes, maks ${MAX_BYTES})`],
      source: file.name,
    };
  }
  const textContent = await file.text();
  const traces: ParsedTrace[] = [];
  const errors: string[] = [];
  if (file.name.endsWith('.jsonl')) {
    textContent.split('\n').forEach((line, index) => {
      if (!line.trim()) return;
      try {
        traces.push(parseTrace(JSON.parse(line), `baris ${index + 1}`));
      } catch (error) {
        errors.push(error instanceof Error ? error.message : String(error));
      }
    });
  } else {
    try {
      const parsed = JSON.parse(textContent);
      const list = Array.isArray(parsed) ? parsed : [parsed];
      list.forEach((item, index) => {
        try {
          traces.push(parseTrace(item, Array.isArray(parsed) ? `item ${index + 1}` : 'trace'));
        } catch (error) {
          errors.push(error instanceof Error ? error.message : String(error));
        }
      });
    } catch (error) {
      errors.push(error instanceof Error ? error.message : String(error));
    }
  }
  return { traces, errors, source: file.name };
}

export function downloadTrace(trace: ExecutionTrace): void {
  const blob = new Blob([JSON.stringify(trace, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = `trace-${trace.trace_id.slice(0, 12)}.json`;
  anchor.click();
  URL.revokeObjectURL(url);
}
