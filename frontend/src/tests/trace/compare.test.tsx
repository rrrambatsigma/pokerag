import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ComparePage } from '../../components/ComparePage';
import { DEFAULT_SETTINGS } from '../../mock/data';
import { traceFixture } from './fixtures';
import type { HealthInfo } from '../../types';
import type { ExecutionTrace } from '../../trace/types';

afterEach(() => {
  vi.restoreAllMocks();
});

const HEALTH: HealthInfo = {
  status: 'ok', snapshot: 's', index_version: 'i', strategy: 'heading',
  collection: 'c', generator: 'g', variant: 'B4', modes: ['hybrid'], tools: [],
  temporal: false, filter: true, selectable_variants: ['B3', 'B4'], pinned: false,
  adapter_paths: {}, adapters_available: {}, adapters_loaded: [],
};

function healthWith(variants: string[]): HealthInfo {
  return { ...HEALTH, variant: variants[0], selectable_variants: variants };
}

function answerResponse(trace: ExecutionTrace | null, text = 'answer') {
  return {
    ok: true,
    json: async () => ({ message: { text, citations: [] }, trace }),
  } as unknown as Response;
}

function failureResponse(status = 500) {
  return { ok: false, status, json: async () => ({ detail: 'boom' }) } as unknown as Response;
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => { resolve = done; });
  return { promise, resolve };
}

async function runOneWith(trace: ExecutionTrace | null, status = 'done') {
  vi.stubGlobal('fetch', vi.fn(async () => answerResponse(trace)));
  render(<ComparePage health={healthWith(['B4'])} settings={DEFAULT_SETTINGS} onInspect={vi.fn()} />);
  fireEvent.change(screen.getByLabelText('Pertanyaan perbandingan'), { target: { value: 'q' } });
  fireEvent.click(screen.getByRole('button', { name: 'Jalankan' }));
  await waitFor(() => expect(screen.getByText(status)).toBeInTheDocument());
}

describe('compare page', () => {
  it('runs supported variants sequentially and renders each trace', async () => {
    let calls = 0;
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        calls += 1;
        return answerResponse(traceFixture({ trace_id: `t-${calls}` }), `answer ${calls}`);
      }),
    );
    render(<ComparePage health={HEALTH} settings={DEFAULT_SETTINGS} onInspect={vi.fn()} />);

    expect(screen.getByLabelText('B3')).toBeInTheDocument();
    expect(screen.queryByLabelText('B6')).toBeNull();
    fireEvent.change(screen.getByLabelText('Pertanyaan perbandingan'), {
      target: { value: 'What type is Cloyster?' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Jalankan' }));
    await waitFor(() => expect(calls).toBe(2));
    expect(await screen.findByText('answer 1')).toBeInTheDocument();
    expect(await screen.findByText('answer 2')).toBeInTheDocument();
    expect(screen.getAllByRole('button', { name: 'Inspect' })).toHaveLength(2);
    expect(screen.getAllByText('t-1').length).toBeGreaterThan(0);
    expect(screen.getAllByText('t-2').length).toBeGreaterThan(0);
  });

  it('keeps partial results when one variant fails', async () => {
    let calls = 0;
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        calls += 1;
        if (calls === 1) return answerResponse(traceFixture(), 'success answer');
        return failureResponse();
      }),
    );
    render(<ComparePage health={HEALTH} settings={DEFAULT_SETTINGS} onInspect={vi.fn()} />);
    fireEvent.change(screen.getByLabelText('Pertanyaan perbandingan'), {
      target: { value: 'q' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Jalankan' }));
    await waitFor(() => expect(calls).toBe(2));
    expect(await screen.findByText('success answer')).toBeInTheDocument();
    expect(screen.getAllByText('error').length).toBeGreaterThan(0);
    expect(screen.getAllByText(/API 500/).length).toBeGreaterThan(0);
  });

  it('separates model citations from display fallback', async () => {
    const trace = traceFixture({
      citations_detail: {
        retrieved: [{ chunk_id: 'retrieved-c1' }],
        model: [{ chunk_id: 'model-c1' }],
        display_fallback: [{ chunk_id: 'fallback-c2' }],
      },
    });
    await runOneWith(trace);
    expect(screen.getByText('model-c1')).toBeInTheDocument();
    expect(screen.getByText('fallback-c2')).toBeInTheDocument();
  });

  it('reports retry even when the final attempt did not trigger another retry', async () => {
    const base = traceFixture().attempts[0];
    const trace = traceFixture({
      retrieval: { mode: 'hybrid', strategy: 'heading', sufficiency: 0.4, filters: null },
      attempts: [
        { ...base, retry_triggered: true, sufficiency: 0.2 },
        {
          ...base,
          attempt_id: 'ret-2',
          attempt: 2,
          reason: 'retry',
          retry_triggered: false,
          retry_new_candidates: [],
          sufficiency: 0.4,
        },
      ],
    });
    await runOneWith(trace);
    expect(screen.getByText('0.4000 / retry')).toBeInTheDocument();
  });

  it('keeps final sufficiency when a retry finds no new candidates', async () => {
    const base = traceFixture().attempts[0];
    const trace = traceFixture({
      retrieval: { mode: 'hybrid', strategy: 'heading', sufficiency: 0.31, filters: null },
      attempts: [
        { ...base, retry_triggered: true, sufficiency: 0.2 },
        {
          ...base,
          attempt_id: 'ret-2',
          attempt: 2,
          reason: 'retry',
          retry_triggered: false,
          retry_new_candidates: [],
          sufficiency: 0.31,
        },
      ],
    });
    await runOneWith(trace);
    expect(screen.getByText('0.3100 / retry')).toBeInTheDocument();
  });

  it('marks missing traces as failed instead of empty evidence', async () => {
    await runOneWith(null, 'error');
    expect(screen.getByText('trace tidak dikembalikan backend')).toBeInTheDocument();
    expect(screen.getAllByText('not recorded').length).toBeGreaterThan(0);
    expect(screen.queryByRole('button', { name: 'Inspect' })).toBeNull();
  });

  it('stops gracefully after the running variant and marks the rest stopped', async () => {
    const gate = deferred<Response>();
    let calls = 0;
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        calls += 1;
        if (calls === 1) return gate.promise;
        return answerResponse(traceFixture({ trace_id: 'second' }), 'second');
      }),
    );
    render(<ComparePage health={healthWith(['B3', 'B4'])} settings={DEFAULT_SETTINGS} onInspect={vi.fn()} />);
    fireEvent.change(screen.getByLabelText('Pertanyaan perbandingan'), { target: { value: 'q' } });
    fireEvent.click(screen.getByRole('button', { name: 'Jalankan' }));
    await waitFor(() => expect(calls).toBe(1));
    fireEvent.click(screen.getByRole('button', { name: 'Stop' }));
    gate.resolve(answerResponse(traceFixture(), 'first'));
    await waitFor(() => expect(screen.getByText('first')).toBeInTheDocument());
    expect(calls).toBe(1);
    expect(screen.getByText('stopped')).toBeInTheDocument();
    expect(screen.getByText(/Stop menunggu varian yang sedang berjalan selesai/)).toBeInTheDocument();
  });

  it('shows metadata filters and flags differences between variants', async () => {
    let calls = 0;
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        calls += 1;
        const filters = calls === 1 ? null : { types: ['water'] };
        return answerResponse(traceFixture({
          trace_id: `filter-${calls}`,
          retrieval: { mode: 'hybrid', strategy: 'heading', sufficiency: 0.9, filters },
        }));
      }),
    );
    render(<ComparePage health={HEALTH} settings={DEFAULT_SETTINGS} onInspect={vi.fn()} />);
    fireEvent.change(screen.getByLabelText('Pertanyaan perbandingan'), { target: { value: 'q' } });
    fireEvent.click(screen.getByRole('button', { name: 'Jalankan' }));
    await waitFor(() => expect(calls).toBe(2));
    expect(await screen.findByText(/"types":\["water"\]/)).toBeInTheDocument();
    expect(screen.getByText('tidak ada filter')).toBeInTheDocument();
    expect(screen.getAllByText('ya').length).toBe(2);
  });

  it('disables execution when backend capabilities are unknown', () => {
    render(<ComparePage health={null} settings={DEFAULT_SETTINGS} onInspect={vi.fn()} />);
    expect(screen.getByText(/Perbandingan tidak tersedia/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Jalankan' })).toBeDisabled();
    expect(screen.queryByLabelText('B4')).toBeNull();
  });
});
