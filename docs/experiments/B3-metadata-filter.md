# B3 — Metadata filter

- queries: 14 dev ber-filter
- qrels: `data/benchmark/qrels/dev_filter.jsonl`
- embedder: `BAAI/bge-m3` @ `5617a9f6…`, CUDA fp16
- reranker: `BAAI/bge-reranker-v2-m3` @ `953dc6f6…`, CPU float32
- mode: `hybrid`, `k = 5,10`
- index fixed: `75f6330e7f01` (11.642 chunk)
- index heading: `fa5a8dafad1e` (27.902 chunk)

Setiap query menyebut tipe dan/atau generasi secara eksplisit. Filter berasal
dari field `filter` di qrels, bukan dari parser teks. Satu-satunya variabel pada
tabel A/B adalah ada/tidaknya filter; query, index, mode, dan reranker sama.

## B3 primary — `fixed`

| Konfigurasi | Filter | recall@5 | recall@10 | mrr@5 | mrr@10 | ndcg@5 | ndcg@10 | span_hit@5 | compliance | empty |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hybrid | off | 0.929 | 1.000 | 0.810 | 0.818 | 0.840 | 0.863 | 0.857 | — | — |
| hybrid | on | 0.929 | 1.000 | 0.810 | 0.818 | 0.840 | 0.863 | 0.857 | 1.000 | 0.000 |
| hybrid + rerank | off | 1.000 | 1.000 | 0.929 | 0.929 | 0.947 | 0.947 | 1.000 | — | — |
| hybrid + rerank | on | 1.000 | 1.000 | 0.929 | 0.929 | 0.947 | 0.947 | 1.000 | 1.000 | 0.000 |

## Sensitivity — `heading`

| Konfigurasi | Filter | recall@5 | recall@10 | mrr@5 | mrr@10 | ndcg@5 | ndcg@10 | span_hit@5 | compliance | empty |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hybrid | off | 1.000 | 1.000 | 0.821 | 0.821 | 0.868 | 0.868 | 1.000 | — | — |
| hybrid | on | 1.000 | 1.000 | 0.821 | 0.821 | 0.868 | 0.868 | 1.000 | 1.000 | 0.000 |
| hybrid + rerank | off | 1.000 | 1.000 | 0.952 | 0.952 | 0.964 | 0.964 | 1.000 | — | — |
| hybrid + rerank | on | 1.000 | 1.000 | 0.952 | 0.952 | 0.964 | 0.964 | 1.000 | 1.000 | 0.000 |

## Temuan

1. **Filter tidak mengubah ranking pada 14 query ini.** Gold document setiap
   query sudah memenuhi tipe/generasi yang diminta, dan kandidat yang lolos
   filter tetap berada di urutan yang sama. Ini bukan kegagalan filter; filter
   bekerja sebagai jaminan kepatuhan metadata, bukan sebagai penambah skor.
2. **Filter compliance = 1.000 dan empty rate = 0.000** pada dua strategy.
   Semua hit yang dikembalikan memenuhi constraint.
3. **Reranker memberi gain besar pada fixed:** MRR@5 0,810 → 0,929 dan nDCG@5
   0,840 → 0,947; span_hit@5 0,857 → 1,000.
4. **Heading tetap lebih tinggi dari fixed pada set ini** (MRR 0,952 vs 0,929;
   nDCG 0,964 vs 0,947), tetapi B3 di ladder memakai `fixed`. Perbedaan ini
   dilaporkan sebagai sensitivity, bukan alasan mengubah B3 diam-diam.
5. Smoke BM25 sebelumnya menunjukkan filter menaikkan MRR 0,637 → 0,673,
   nDCG 0,730 → 0,756, dan span_hit@5 0,929 → 1,000. Angka itu tetap disimpan
   sebagai lampiran, bukan hasil B3 final.

## Reproduksi

```bash
# dense harus hidup lebih dulu
pokerag-retrieve --config configs/retrieval.v2.yaml check --strategy fixed
pokerag-retrieve --config configs/retrieval.v2.yaml search \
  "What type is Charizard?" --mode dense --strategy fixed

# B3 primary: fixed, hybrid + reranker
HF_HUB_OFFLINE=1 pokerag-retrieve --config configs/retrieval.v2.yaml eval \
  --qrels data/benchmark/qrels/dev_filter.jsonl \
  --strategy fixed --modes hybrid --k 5,10 --no-filters \
  --rerank --rerank-device cpu \
  --output artifacts/reports/b3-filter-hybrid-fixed-rerank-off.json --no-docs

HF_HUB_OFFLINE=1 pokerag-retrieve --config configs/retrieval.v2.yaml eval \
  --qrels data/benchmark/qrels/dev_filter.jsonl \
  --strategy fixed --modes hybrid --k 5,10 \
  --rerank --rerank-device cpu \
  --output artifacts/reports/b3-filter-hybrid-fixed-rerank-on.json --no-docs
```

Untuk sensitivity `heading`, ganti `--strategy heading`. Reranker memakai CPU
karena RTX 2050 4 GB tidak cukup untuk `bge-m3` dan `bge-reranker-v2-m3`
sekaligus; embedder tetap di GPU.

## Batasan

- Hanya 14 query dev; label dokumen/evidence diturunkan dari dev qrels dan
  belum melalui adjudikasi.
- Filter adalah post-filter, bukan filter ANN native. Filter yang sangat langka
  bisa menghasilkan kurang dari `top_k`.
- Satu snapshot hanya punya satu `revid` per dokumen.
- Angka ini retrieval-only; belum menilai jawaban generator B3.
- `HF_HUB_OFFLINE=1` dipakai karena HEAD request ke HF pada mesin ini kadang
  menggantung; model sudah ada di cache.
