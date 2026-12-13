import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ComparePage } from '../../components/ComparePage';
import { DEFAULT_SETTINGS } from '../../mock/data';
import { traceFixture } from './fixtures';

afterEach(() => {
  vi.restoreAllMocks();
});

describe('compare page', () => {
  it('runs supported variants sequentially and renders each trace', async () => {
    let calls = 0;
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        calls += 1;
        return {
          ok: true,
          json: async () => ({
            message: { text: `answer ${calls}`, citations: [] },
            trace: traceFixture({ trace_id: `t-${calls}` }),
          }),
        } as unknown as Response;
      }),
    );
    const onInspect = vi.fn();
    render(
      <ComparePage
        health={{
          status: 'ok', snapshot: 's', index_version: 'i', strategy: 'heading',
          collection: 'c', generator: 'g', variant: 'B4', modes: ['hybrid'], tools: [],
          temporal: false, filter: true, selectable_variants: ['B3', 'B4'], pinned: false,
        }}
        settings={DEFAULT_SETTINGS}
        onInspect={onInspect}
      />,
    );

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
  });

  it('keeps partial results when one variant fails', async () => {
    let calls = 0;
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        calls += 1;
        if (calls === 1) {
          return { ok: true, json: async () => ({ message: { text: 'ok', citations: [] }, trace: traceFixture() }) } as unknown as Response;
        }
        return { ok: false, status: 500, json: async () => ({ detail: 'boom' }) } as unknown as Response;
      }),
    );
    render(
      <ComparePage
        health={{
          status: 'ok', snapshot: 's', index_version: 'i', strategy: 'heading',
          collection: 'c', generator: 'g', variant: 'B4', modes: ['hybrid'], tools: [],
          temporal: false, filter: true, selectable_variants: ['B3', 'B4'], pinned: false,
        }}
        settings={DEFAULT_SETTINGS}
        onInspect={vi.fn()}
      />,
    );
    fireEvent.change(screen.getByLabelText('Pertanyaan perbandingan'), {
      target: { value: 'q' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Jalankan' }));
    await waitFor(() => expect(calls).toBe(2));
    expect(await screen.findByText('ok')).toBeInTheDocument();
    expect((await screen.findAllByText(/API 500|error/)).length).toBeGreaterThan(0);
  });
});
