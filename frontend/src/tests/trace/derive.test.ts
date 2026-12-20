import { describe, expect, it } from 'vitest';
import { activeVersusWall, contributionTotal, evidenceOverlap, rankChanges, stageMatrix } from '../../trace/derive';
import { traceFixture } from './fixtures';

describe('trace derivation', () => {
  it('separates missing stage from skipped stage', () => {
    const matrix = stageMatrix(traceFixture());
    expect(matrix.find((item) => item.name === 'sufficiency')?.status).toBe('not_recorded');
    expect(matrix.find((item) => item.name === 'tools')?.status).toBe('skipped');
  });

  it('sums RRF contributions', () => {
    const candidate = traceFixture().attempts[0].subqueries[0].fused_full?.[1];
    expect(candidate && contributionTotal(candidate)).toBeCloseTo(0.15);
  });

  it('computes rerank rank changes', () => {
    const changes = rankChanges(traceFixture().attempts[0]);
    expect(changes.get('c1')?.after).toBe(1);
  });

  it('computes evidence overlap and timing', () => {
    const other = traceFixture({ trace_id: 'trace-2', variant: 'B3' });
    expect(evidenceOverlap([traceFixture(), other])['B4-B3']).toBe(2);
    expect(activeVersusWall(traceFixture())).toEqual({ active: 1200, wall: 3000 });
  });
});
