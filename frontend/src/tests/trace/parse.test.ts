import { describe, expect, it } from 'vitest';
import { parseTrace, isExecutionTrace } from '../../trace/parse';
import { traceFixture } from './fixtures';

describe('trace parser', () => {
  it('accepts v2 traces', () => {
    const parsed = parseTrace(traceFixture());
    expect(parsed.trace.trace_version).toBe('v2');
    expect(parsed.warnings).toEqual([]);
  });

  it('warns for incomplete and unsupported version', () => {
    const parsed = parseTrace(traceFixture({ complete: false, trace_version: 'v1' }));
    expect(parsed.warnings.length).toBeGreaterThan(0);
  });

  it('rejects malformed input', () => {
    expect(isExecutionTrace({})).toBe(false);
    expect(() => parseTrace({ trace_version: 'v2' })).toThrow();
  });

  it('marks missing arrays explicitly', () => {
    const fixture = traceFixture() as unknown as Record<string, unknown>;
    delete fixture.resource_samples;
    const parsed = parseTrace(fixture);
    expect(parsed.trace.resource_samples).toEqual([]);
    expect(parsed.warnings).toContain('resource_samples tidak tersedia');
  });
});
