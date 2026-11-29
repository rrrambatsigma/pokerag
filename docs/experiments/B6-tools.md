# B6 — Guarded tool calling

- parent: B4
- base model: `Qwen/Qwen2.5-1.5B-Instruct`
- tools: `document_version`, `generation_check`
- policy: maksimal 2 call/query, timeout 2 detik, output maksimal 4.000 karakter
- status: implementasi selesai, **run A5 belum dijalankan** karena mesin ini
  belum punya model Qwen di GPU.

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
| trace dipertahankan verifier | lulus |
| API mengembalikan `toolCalls` | lulus |

Smoke pada katalog nyata:

- `document_version("bulba:0002363")` -> Charizard, `revid` 4651666,
  `rev_timestamp` 2026-10-23T01:25:46Z, snapshot `pokerag-corpus-v2`.
- `generation_check("bulba:0002080", claimed_generation=3)` -> Treecko,
  dex 252, Generation III, `matches_claim=true`.
- `document_version("../../etc/passwd")` -> `authorized=false`,
  `error=unknown_doc`.

## Rencana run A5

Query set: `data/benchmark/tools/dev_tools.jsonl` (15 query dev).

Bandingkan:

1. B4 tanpa tool.
2. B6 dengan tool.

Metrik:

- tool selection accuracy
- argument accuracy
- execution success rate
- unauthorized tool block rate
- answer correctness (human judgment)
- citation support (qrels/judgment)
- latency p50/p95

Tool metrics bisa dihitung tanpa qrels. Answer correctness dan citation support
ditandai `n/a` sampai adjudikasi test selesai; jangan klaim A5 final sebelum itu.

## Perintah yang disiapkan

```bash
# audit tool tanpa model
pokerag-tools document_version --doc-id bulba:0002363
pokerag-tools generation_check --entity Treecko --claimed-generation 3

# run A5
pokerag-generate --variant B4 --queries data/benchmark/tools/dev_tools.jsonl \
  --limit 15 --device cuda --out-root artifacts/runs

pokerag-generate --variant B6 --queries data/benchmark/tools/dev_tools.jsonl \
  --limit 15 --device cuda --out-root artifacts/runs
```

## Batasan

- Satu snapshot hanya punya satu `revid` per dokumen; temporal checking di sini
  adalah konsistensi terhadap snapshot, bukan histori lintas waktu.
- Model 1.5B bisa gagal memilih tool; fallback harus dibaca sebagai perilaku
  sistem, bukan disembunyikan.
- Trace membuktikan tool dieksekusi; ia tidak membuktikan model memahami hasil.
