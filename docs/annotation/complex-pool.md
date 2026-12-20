# Complex Qrels Pool

Dibuat oleh `pokerag-eval pool` lalu `scripts/augment_complex_pool.py`.

| Item | Nilai |
|---|---:|
| Query | 20 |
| Passage pool-only | 408 |
| Passage curator | 12 |
| Passage augmented | 420 |
| Passage per query min / rata-rata / maks | 16 / 21,0 / 26 |
| Query yang butuh tambahan curator | 7 |

## Ketersediaan evidence

| Query | Answerability | Evidence wajib | Di pool | Curator |
|---|---|---:|---:|---:|
| c0001 | answerable | 2 | 0 | 2 |
| c0002 | answerable | 2 | 1 | 1 |
| c0003 | answerable | 2 | 2 | 0 |
| c0004 | answerable | 2 | 0 | 2 |
| c0005 | answerable | 1 | 1 | 0 |
| c0006 | answerable | 1 | 1 | 0 |
| c0007 | answerable | 1 | 1 | 0 |
| c0008 | answerable | 1 | 1 | 0 |
| c0009 | answerable | 2 | 0 | 2 |
| c0010 | answerable | 3 | 3 | 0 |
| c0011 | answerable | 3 | 1 | 2 |
| c0012 | answerable | 2 | 0 | 2 |
| c0013 | answerable | 1 | 1 | 0 |
| c0014 | answerable | 1 | 1 | 0 |
| c0015 | answerable | 1 | 1 | 0 |
| c0016 | answerable | 1 | 1 | 0 |
| c0017 | unanswerable | 0 | 0 | 0 |
| c0018 | unanswerable | 0 | 0 | 0 |
| c0019 | answerable | 2 | 1 | 1 |
| c0020 | unanswerable | 0 | 0 | 0 |

## Interpretasi

- `pool-only` adalah 408 passage dari top-10 empat metode.
- `curator` adalah passage yang lolos validasi korpus tetapi tidak ditemukan retrieval.
- Payload anotator tidak memuat metode, rank, label harapan, atau jawaban.
- Ekspor anotator mencatat `dataset: complex` dan pool hash.

