import type { ExecutionTrace, ParsedTrace, TraceImportResult } from './types';

const MAX_BYTES = 20 * 1024 * 1024;

export function isExecutionTrace(value: unknown): value is ExecutionTrace {
  if (!value || typeof value !== 'object') return false;
  const item = value as Record<string, unknown>;
  return (
    typeof item.trace_id === 'string' &&
    typeof item.trace_version === 'string' &&
    typeof item.variant === 'string' &&
    Array.isArray(item.events) &&
    Array.isArray(item.attempts) &&
    Array.isArray(item.generation_calls)
  );
}

export function parseTrace(value: unknown, source = 'trace'): ParsedTrace {
  if (!isExecutionTrace(value)) {
    throw new Error(`${source}: bukan ExecutionTrace yang valid`);
  }
  const trace = value as ExecutionTrace;
  const warnings: string[] = [];
  if (trace.trace_version !== 'v2') {
    warnings.push(`schema ${trace.trace_version} tidak didukung penuh; hanya field v2 yang ditampilkan`);
  }
  if (!trace.complete) warnings.push('trace ditandai tidak lengkap');
  if (trace.instrumentation_errors.length > 0) {
    warnings.push(`${trace.instrumentation_errors.length} error instrumentasi`);
  }
  if (!Array.isArray(trace.resource_samples)) {
    trace.resource_samples = [];
    warnings.push('resource_samples tidak tersedia');
  }
  if (!Array.isArray(trace.verification_attempts)) {
    trace.verification_attempts = [];
    warnings.push('verification_attempts tidak tersedia');
  }
  return { trace, warnings };
}

export async function parseTraceFile(file: File): Promise<TraceImportResult> {
  if (file.size > MAX_BYTES) {
    return {
      traces: [],
      errors: [`berkas terlalu besar (${file.size} bytes, maks ${MAX_BYTES})`],
      source: file.name,
    };
  }
  const text = await file.text();
  const traces: ParsedTrace[] = [];
  const errors: string[] = [];
  if (file.name.endsWith('.jsonl')) {
    text.split('\n').forEach((line, index) => {
      if (!line.trim()) return;
      try {
        traces.push(parseTrace(JSON.parse(line), `baris ${index + 1}`));
      } catch (error) {
        errors.push(error instanceof Error ? error.message : String(error));
      }
    });
  } else {
    try {
      const parsed = JSON.parse(text);
      const list = Array.isArray(parsed) ? parsed : [parsed];
      list.forEach((item, index) => {
        try {
          traces.push(parseTrace(item, `item ${index + 1}`));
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
