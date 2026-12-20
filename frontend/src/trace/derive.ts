import type { AttemptTrace, CandidateTrace, ExecutionTrace } from './types';

export function stageMatrix(trace: ExecutionTrace): Array<{ name: string; status: string }> {
  const names = ['planning', 'retrieval', 'sufficiency', 'generation', 'tools', 'verification', 'citations'];
  return names.map((name) => ({
    name,
    status: (trace.stages ?? []).find((stage) => stage.name === name)?.status ?? 'not_recorded',
  }));
}

export function observedComponents(
  trace: ExecutionTrace,
): Array<{ name: string; observed: boolean }> {
  const attempts = trace.attempts ?? [];
  const subqueries = attempts.flatMap((attempt) => attempt.subqueries ?? []);
  return [
    { name: 'dense', observed: subqueries.some((sub) => sub.dense != null) },
    { name: 'bm25', observed: subqueries.some((sub) => sub.bm25 != null) },
    {
      name: 'rrf',
      observed: subqueries.some(
        (sub) => (sub.fused_full?.length ?? 0) > 0 || (sub.fused_selected?.length ?? 0) > 0,
      ),
    },
    { name: 'rerank', observed: attempts.some((attempt) => attempt.rerank?.enabled === true) },
    { name: 'sufficiency', observed: attempts.some((attempt) => attempt.sufficiency != null) },
    {
      name: 'retry',
      observed:
        attempts.some((attempt) => attempt.reason === 'retry') ||
        attempts.some((attempt) => attempt.retry_triggered === true),
    },
    { name: 'generation', observed: (trace.generation_calls ?? []).length > 0 },
    { name: 'tools', observed: (trace.tool_calls ?? []).length > 0 },
    { name: 'verification', observed: (trace.verification_attempts ?? []).length > 0 },
    { name: 'temporal', observed: trace.temporal != null },
    { name: 'citations', observed: trace.citations_detail != null },
  ];
}

export function contributionTotal(candidate: CandidateTrace): number {
  return Object.values(candidate.contributions ?? {}).reduce((sum, value) => sum + value, 0);
}

export function rankChanges(
  attempt: AttemptTrace,
): Map<string, { before?: number; after?: number; score?: number }> {
  const changes = new Map<string, { before?: number; after?: number; score?: number }>();
  attempt.subqueries[0]?.fused_selected?.forEach((item) => {
    changes.set(item.chunk_id, { before: item.rank });
  });
  attempt.rerank?.selected.forEach((item) => {
    const current = changes.get(item.chunk_id) ?? {};
    changes.set(item.chunk_id, { ...current, after: item.rank, score: item.score });
  });
  return changes;
}

export function evidenceOverlap(traces: ExecutionTrace[]): Record<string, number> {
  const sets = traces.map(
    (trace) =>
      new Set(
        (trace.attempts.at(-1)?.final_evidence ?? []).map((item) => item.chunk_id),
      ),
  );
  const result: Record<string, number> = {};
  traces.forEach((trace, index) => {
    traces.forEach((other, otherIndex) => {
      if (otherIndex <= index) return;
      const shared = [...sets[index]].filter((id) => sets[otherIndex].has(id));
      result[`${trace.variant}-${other.variant}`] = shared.length;
    });
  });
  return result;
}

export function formatMs(value?: number | null): string {
  if (value == null) return 'not recorded';
  return `${value.toFixed(value >= 100 ? 0 : 1)} ms`;
}

export function formatTokens(prompt?: number | null, completion?: number | null): string {
  if (prompt == null && completion == null) return 'not recorded';
  return `${prompt ?? '?'} / ${completion ?? '?'}`;
}

export function activeVersusWall(trace: ExecutionTrace): { active?: number; wall?: number } {
  return {
    active: trace.run_timing?.active_ms,
    wall: trace.run_timing?.elapsed_wall_ms,
  };
}
