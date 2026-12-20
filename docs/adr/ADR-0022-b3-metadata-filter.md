# ADR-0022 — Metadata filter untuk B3

**Status:** diterima
**Tanggal:** 2026-11-29

## Konteks

Brief B3 menetapkan hybrid retrieval dengan BM25, dense, fusion, reranker,
dan **metadata filter**. Pipeline yang ada sudah punya empat komponen pertama,
tetapi belum punya cara membatasi kandidat berdasarkan metadata dokumen. Qdrant
payload sengaja hanya menyimpan field sitasi (`doc_id`, `url`, `revid`,
`heading_path`, offset), bukan tipe Pokémon atau nomor dex. Menambah field itu
ke payload berarti membangun ulang index yang sudah dibekukan.

## Keputusan

1. **Filter bersifat eksplisit per query.** Pipeline tidak menebak constraint
   dari teks pertanyaan. Eksperimen jadi bisa mengatakan persis variabel apa
   yang berubah.
2. **Dimensi filter:** `types` (mode `any`/`all`), `generations` (Gen I–III
   dari National Dex), `doc_ids`, dan `heading_contains`. Metadata diambil dari
   `documents.parquet` lewat `DocMeta`; heading diambil dari chunk.
3. **Filter diterapkan sebagai post-filter** pada kandidat dense dan BM25,
   sebelum fusion dan reranking. Saat filter aktif, kandidat diperbesar ke
   `max(4 × top_k, 100)` lalu dibatasi jumlah baris snapshot.
4. **Strict, tanpa pelonggaran diam-diam.** Kalau tidak ada kandidat yang
   cocok, hasilnya kosong dan sistem abstain. Kalau nanti dibutuhkan fallback,
   fallback harus eksplisit dan tercatat.
5. **Filter diekspos di CLI, API, dan qrels.** `pokerag-retrieve search`
   menerima `--filter-*`; `/api/search` dan `/api/chat` menerima filter; qrels
   boleh membawa objek `filter` per query untuk eksperimen A/B.
6. **Index tidak dibangun ulang.** Filter native Qdrant ditunda sampai ada
   alasan kuat untuk membayar rebuild.

## Konsekuensi

- B3 sekarang memenuhi komponen metadata filter tanpa menyentuh index.
- Filter langka bisa mengembalikan kurang dari `top_k` karena kandidat awal
  terbatas. Ini dilaporkan lewat `empty_rate` dan `filter_compliance`.
- Jalur tanpa filter tidak berubah; regression test membandingkan hasilnya.
- Eksperimen B3 memakai qrels dev ber-filter (`data/benchmark/qrels/dev_filter.jsonl`)
  dan membandingkan filter off vs on pada query, index, mode, dan reranker yang
  sama.
- Angka hybrid final menunggu embedder `bge-m3`; smoke test BM25 sudah bisa
  dijalankan tanpa model.

## Alternatif yang ditolak

- **Rebuild index dengan `types`/`dex` di payload.** Lebih cepat saat query,
  tetapi memaksa embedding ulang dan menggeser `index_version`. Belum sepadan
  untuk 14 query dev.
- **Mengurai constraint dari teks query.** Terlihat pintar, tetapi rapuh dan
  mencampur dua variabel: kualitas parser dan kualitas filter.
- **Melonggarkan filter otomatis saat hasil kosong.** Menyembunyikan kegagalan
  dan membuat metrik filter tidak bisa dipercaya.
