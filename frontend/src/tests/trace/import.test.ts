import { describe, expect, it } from 'vitest';
import { parseTraceFile } from '../../trace/parse';
import { traceFixture } from './fixtures';

describe('trace import', () => {
  it('imports one trace per JSONL line and reports malformed lines', async () => {
    const body = `${JSON.stringify(traceFixture())}\nnot-json\n${JSON.stringify(traceFixture({ trace_id: 'trace-2' }))}\n`;
    const file = {
      name: 'traces.jsonl',
      size: body.length,
      text: async () => body,
    } as unknown as File;
    const result = await parseTraceFile(file);
    expect(result.traces).toHaveLength(2);
    expect(result.errors).toHaveLength(1);
    expect(result.traces[1].trace.trace_id).toBe('trace-2');
  });

  it('rejects oversized files', async () => {
    const file = {
      name: 'big.json',
      size: 21 * 1024 * 1024,
      text: async () => '{}',
    } as unknown as File;
    const result = await parseTraceFile(file);
    expect(result.traces).toHaveLength(0);
    expect(result.errors[0]).toContain('terlalu besar');
  });
});
