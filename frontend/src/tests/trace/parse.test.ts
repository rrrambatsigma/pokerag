import { describe, expect, it } from 'vitest';
import { parseTrace, isExecutionTrace } from '../../trace/parse';
import { traceFixture } from './fixtures';

describe('trace parser', () => {
  it('accepts v2 traces', () => {
    const parsed = parseTrace(traceFixture());
    expect(parsed.trace.trace_version).toBe('v2');
    expect(parsed.warnings).toEqual([]);
  });

  it('warns for incomplete traces', () => {
    const parsed = parseTrace(traceFixture({ complete: false }));
    expect(parsed.warnings).toContain('trace ditandai tidak lengkap');
  });

  it('rejects unsupported schema versions explicitly', () => {
    expect(() => parseTrace(traceFixture({ trace_version: 'v1' }))).toThrow(/tidak didukung/);
  });

  it('rejects malformed input', () => {
    expect(isExecutionTrace({})).toBe(false);
    expect(() => parseTrace({ trace_version: 'v2' })).toThrow();
  });

  it('marks missing arrays explicitly', () => {
    const fixture = traceFixture() as unknown as Record<string, unknown>;
    delete fixture.resource_samples;
    const parsed = parseTrace(fixture);
    expect(parsed.trace.resource_samples).toBeUndefined();
    expect(parsed.warnings).toContain('resource_samples tidak tersedia');
  });

  it('rejects malformed nested candidates and citations', () => {
    const badCandidate = traceFixture() as unknown as Record<string, unknown>;
    (badCandidate.attempts as Array<Record<string, unknown>>)[0].final_evidence = [
      { chunk_id: 'c1', score: 1 },
    ];
    expect(() => parseTrace(badCandidate)).toThrow(/final_evidence/);

    const badCitations = traceFixture() as unknown as Record<string, unknown>;
    badCitations.citations_detail = { retrieved: [], model: 'nope', display_fallback: [] };
    expect(() => parseTrace(badCitations)).toThrow(/citations_detail.model/);
  });

  it('rejects malformed subquery objects', () => {
    const fixture = traceFixture() as unknown as Record<string, unknown>;
    const attempts = fixture.attempts as Array<Record<string, unknown>>;
    const subqueries = attempts[0].subqueries as Array<Record<string, unknown>>;
    subqueries[0].dense = { requested: 20, actual: 2, hits: [{ chunk_id: 'c1' }] };
    expect(() => parseTrace(fixture)).toThrow(/dense.hits/);
  });

  it('keeps missing optional observations missing', () => {
    const fixture = traceFixture() as unknown as Record<string, unknown>;
    delete fixture.tool_calls;
    const parsed = parseTrace(fixture);
    expect(parsed.trace.tool_calls).toBeUndefined();
    expect(parsed.warnings).toContain('tool_calls tidak tersedia');
  });
});
