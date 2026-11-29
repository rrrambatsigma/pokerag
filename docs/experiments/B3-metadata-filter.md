# B3 — Metadata filter

- queries: 14 dev ber-filter
- qrels: `data/benchmark/qrels/dev_filter.jsonl`
- strategy: `heading`
- index_version: `fa5a8dafad1e`
- mode pada smoke test: `bm25`
- catatan: angka **hybrid** menunggu embedder `bge-m3`; tabel ini adalah smoke
  test pipeline filter, bukan hasil final B3.

Setiap query menyebut tipe dan/atau generasi secara eksplisit. Filter yang
dipakai berasal dari field `filter` di qrels, bukan dari parser teks. Satu-
satunya variabel yang berubah adalah ada/tidaknya filter; index, query, dan
mode tetap sama.

| Mode | Filter | recall@5 | recall@10 | mrr@5 | mrr@10 | ndcg@5 | ndcg@10 | span_hit@5 | span_hit@10 | filter_compliance | empty_rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | off | 1.000 | 1.000 | 0.637 | 0.637 | 0.730 | 0.730 | 0.929 | 1.000 | — | — |
| `bm25` | on | 1.000 | 1.000 | 0.673 | 0.673 | 0.756 | 0.756 | 1.000 | 1.000 | 1.000 | 0.000 |

Temuan sementara: pada 14 query ini filter menaikkan MRR@5 dari 0,637 ke
0,673, nDCG@5 dari 0,730 ke 0,756, dan span_hit@5 dari 0,929 ke 1,000. Semua
hit yang dikembalikan memenuhi filter. Recall tidak berubah karena kandidat
BM25 sudah memuat dokumen gold pada kedalaman yang diukur.

## Reproduksi

```bash
pokerag-retrieve --config configs/retrieval.serve.yaml eval \
  --qrels data/benchmark/qrels/dev_filter.jsonl \
  --modes bm25 --k 5,10 --no-filters \
  --output artifacts/reports/b3-filter-bm25-off.json --no-docs

pokerag-retrieve --config configs/retrieval.serve.yaml eval \
  --qrels data/benchmark/qrels/dev_filter.jsonl \
  --modes bm25 --k 5,10 \
  --output artifacts/reports/b3-filter-bm25-on.json --no-docs
```

Untuk B3 final, jalankan `--modes hybrid` dengan embedder `bge-m3` dan
`configs/retrieval.v2.yaml`.

## Batasan

- Hanya 14 query dev; label dokumen/evidence diturunkan dari dev qrels dan
  belum melalui adjudikasi.
- Filter adalah post-filter, bukan filter ANN native. Filter yang sangat langka
  bisa menghasilkan kurang dari `top_k`.
- Smoke test memakai BM25 karena mesin ini belum punya `bge-m3`; angka hybrid
  belum boleh diklaim sebagai hasil B3 final.
