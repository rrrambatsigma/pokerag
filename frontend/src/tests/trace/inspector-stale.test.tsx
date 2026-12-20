import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { ChunkLookup } from '../../api/client';

vi.mock('../../api/client', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../api/client')>();
  return { ...actual, getChunks: vi.fn() };
});

import { getChunks } from '../../api/client';
import { TraceInspector } from '../../components/TraceInspector';
import { traceFixture } from './fixtures';

const mocked = vi.mocked(getChunks);

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => { resolve = done; });
  return { promise, resolve };
}

function lookup(items: Array<{ chunk_id: string; text: string }>): ChunkLookup {
  return {
    items: items.map((item) => ({
      chunk_id: item.chunk_id,
      doc_id: 'd1',
      text: item.text,
      heading_path: [],
      char_start: 0,
      char_end: 1,
      url: '',
    })),
    missing: [],
    requested: items.length,
    batches: 1,
  };
}

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

describe('inspector chunk lookup', () => {
  it('ignores a stale response after switching traces', async () => {
    const gate = deferred<ChunkLookup>();
    mocked.mockReturnValueOnce(gate.promise);
    const first = traceFixture();
    const second = traceFixture({ trace_id: 'trace-2' });
    const { rerender } = render(
      <TraceInspector trace={first} warnings={[]} onImport={vi.fn()} />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Retrieval' }));
    fireEvent.click(screen.getAllByRole('button', { name: 'Muat teks' })[0]);

    rerender(<TraceInspector trace={second} warnings={[]} onImport={vi.fn()} />);
    gate.resolve(lookup([{ chunk_id: 'c1', text: 'STALE PASSAGE' }]));
    await Promise.resolve();

    expect(screen.queryByText('STALE PASSAGE')).toBeNull();
  });

  it('does not guess an identity when the trace lacks one', async () => {
    const trace = traceFixture({
      effective_config: { variant: 'B4', corpus: {}, retrieval: {} },
    });
    render(<TraceInspector trace={trace} warnings={[]} onImport={vi.fn()} />);
    fireEvent.click(screen.getByRole('button', { name: 'Retrieval' }));
    fireEvent.click(screen.getAllByRole('button', { name: 'Muat teks' })[0]);

    await waitFor(() => expect(mocked).not.toHaveBeenCalled());
    expect(screen.getByText(/identitas corpus tidak lengkap/)).toBeInTheDocument();
  });
});
