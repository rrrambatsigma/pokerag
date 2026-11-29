# B6 — Guarded tool calling

- parent: B4
- base model: `Qwen/Qwen2.5-1.5B-Instruct`
- tools: `document_version`, `generation_check`
- policy: maksimal 2 call/query, timeout 2 detik, output maksimal 4.000 karakter
- temporal checker: deterministik, status `match`/`mismatch`/`unverified`/`not_applicable`
- verifikasi: verifier LLM + temporal check + tool consistency
- status: implementasi selesai, **run A5 belum dijalankan** karena bobot Qwen
  belum dimuat di GPU.

## Yang sudah diuji offline

| Pemeriksaan | Hasil |
|---|---|
| `document_version` mengembalikan revid/timestamp | lulus |
| `generation_check` batas 151/152/251/252/386 | lulus |
| `claimed_generation` cocok/tidak | lulus |
| `doc_id` path traversal / unknown | ditolak |
| tool di luar allowlist | ditolak |
| argumen ekstra/tipe salah | ditolak |
| output terlalu besar | ditolak |
| agent: tool -> hasil -> jawaban | lulus |
| agent: tool error -> fallback/abstain | lulus |
| batas 2 call | lulus |
| duplicate call ditolak | lulus |
| authorization summary | lulus |
| temporal: revid/tanggal/generasi cocok | lulus |
| temporal mismatch -> repair -> abstain | lulus |
| klaim temporal tanpa tool -> unverified | lulus |
| trace dipertahankan verifier | lulus |
| API mengembalikan `toolCalls` + temporal + verification | lulus |

Smoke pada katalog nyata:

- `document_version("bulba:0002363")` -> Charizard, `revid` 4651666,
  `rev_timestamp` 2026-10-23T01:25:46Z, snapshot `pokerag-corpus-v2`.
- `generation_check("bulba:0002080", claimed_generation=3)` -> Treecko,
  dex 252, Generation III, `matches_claim=true`.
- `document_version("../../etc/passwd")` -> `authorized=false`,
  `error=unknown_doc`.

## Run A5

Query set: `data/benchmark/tools/dev_tools.jsonl` (15 query dev).

Setup yang dipakai:

- generator: Qwen2.5-1.5B-Instruct, 4-bit NF4
- embedder: `bge-m3` di GPU
- reranker: `bge-reranker-v2-m3` di CPU (VRAM 4 GB)
- retrieval: hybrid fixed, top-5, reranker 20 kandidat
- verifier: aktif; temporal checker aktif untuk B6

Bandingkan:

1. B4 tanpa tool.
2. B6 dengan tool, temporal check, dan deterministic tool-answer renderer.

### Baseline B4

| Metrik | B4 |
|---|---:|
| tool selection accuracy | 0.000 |
| argument accuracy | 0.000 |
| execution success rate | 0.000 |
| temporal match rate | 0.000 |
| abstain rate | 0.133 |

B4 menjawab dari evidence tanpa metadata tool. Inspeksi manual pada 15 query:
8/15 benar (terutama pertanyaan generasi yang mudah), 5/15 salah pada
revisi/snapshot, dan 2/15 abstain pada klaim generasi yang salah. Angka ini
adalah pilot dev, bukan human judgment final.

### B6

Hasil B6 diisi setelah run 15 query selesai. Status saat dokumen ini ditulis:
run sedang dijalankan; tabel B6 belum diklaim.

Metrik:

- tool selection accuracy
- argument accuracy
- execution success rate
- temporal match rate
- abstain rate
- answer correctness (human judgment)
- citation support (qrels/judgment)
- latency p50/p95

Tool dan temporal metrics dihitung deterministik. Answer correctness dan
citation support ditandai `n/a` sampai adjudikasi test selesai; jangan klaim A5
final sebelum itu.

## Perintah yang disiapkan

```bash
# audit tool tanpa model
pokerag-tools document_version --doc-id bulba:0002363
pokerag-tools generation_check --entity Treecko --claimed-generation 3

# run A5 (4-bit untuk RTX 2050 4 GB; reranker di CPU)
pokerag-generate --variant B4 --queries data/benchmark/tools/dev_tools.jsonl \
  --limit 15 --device cuda --load-in-4bit --reranker-device cpu \
  --out-root artifacts/runs

pokerag-generate --variant B6 --queries data/benchmark/tools/dev_tools.jsonl \
  --limit 15 --device cuda --load-in-4bit --reranker-device cpu \
  --out-root artifacts/runs

python scripts/score_b6_tools.py \
  --predictions artifacts/runs/B6-r00/predictions.jsonl
```

## Batasan

- Satu snapshot hanya punya satu `revid` per dokumen; temporal checking di sini
  adalah konsistensi terhadap snapshot, bukan histori lintas waktu.
- Model 1.5B bisa gagal memilih tool; fallback harus dibaca sebagai perilaku
  sistem, bukan disembunyikan.
- Trace membuktikan tool dieksekusi; ia tidak membuktikan model memahami hasil.
