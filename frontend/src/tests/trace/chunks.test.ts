import { beforeEach, describe, expect, it, vi } from 'vitest';
import { clearChunkCache, getChunks } from '../../api/client';

function chunkResponse(url: string) {
  const params = new URLSearchParams(url.split('?')[1]);
  const ids = (params.get('ids') ?? '').split(',').filter(Boolean);
  return {
    ok: true,
    json: async () => ({
      snapshot: params.get('snapshot'),
      strategy: params.get('strategy'),
      index_version: params.get('index_version'),
      items: ids.map((id) => ({
        chunk_id: id,
        doc_id: 'd1',
        text: `text ${id}`,
        heading_path: [],
        char_start: 0,
        char_end: 1,
        url: '',
      })),
      missing: [],
    }),
  } as unknown as Response;
}

beforeEach(() => {
  clearChunkCache();
  vi.restoreAllMocks();
});

describe('chunk lookup', () => {
  it('keys the cache by snapshot, strategy, index version, and id', async () => {
    const fetchMock = vi.fn(async (url: string) => chunkResponse(url));
    vi.stubGlobal('fetch', fetchMock);

    await getChunks(['a'], 'snap', 'heading', 'idx');
    await getChunks(['a'], 'snap', 'heading', 'idx');
    expect(fetchMock).toHaveBeenCalledTimes(1);

    await getChunks(['a'], 'snap', 'fixed', 'idx');
    expect(fetchMock).toHaveBeenCalledTimes(2);

    await getChunks(['a'], 'snap', 'heading', 'idx2');
    expect(fetchMock).toHaveBeenCalledTimes(3);
  });

  it('batches more than 50 ids and reports missing ids', async () => {
    const fetchMock = vi.fn(async (url: string) => chunkResponse(url));
    vi.stubGlobal('fetch', fetchMock);
    const ids = Array.from({ length: 60 }, (_, index) => `c${index}`);

    const result = await getChunks(ids, 'snap', 'heading', 'idx');

    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(result.requested).toBe(60);
    expect(result.batches).toBe(2);
    expect(result.items).toHaveLength(60);
    expect(result.missing).toEqual([]);
  });

  it('refuses a lookup without an exact identity', async () => {
    await expect(getChunks(['a'], '', 'heading', 'idx')).rejects.toThrow(/identitas corpus/);
  });

  it('rejects responses whose identity does not match the request', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({
        ok: true,
        json: async () => ({
          snapshot: 'other',
          strategy: 'heading',
          index_version: 'idx',
          items: [],
          missing: [],
          }),
      } as unknown as Response)),
    );
    await expect(getChunks(['a'], 'snap', 'heading', 'idx')).rejects.toThrow(/identitas chunk berubah/);
  });
});
