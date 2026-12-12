# ADR-0023 — Addendum kurator untuk evidence multi-hop

**Status:** diterima
**Tanggal:** 2026-11-30

## Konteks

Dua belas query multi-hop membandingkan dua Pokémon, tetapi pool retrieval hanya
memuat Infobox salah satu entitas. Infobox entitas kedua tidak pernah ditawarkan
ke anotator, sehingga passage yang memuat egg group-nya tidak mungkin diberi
label. Akibatnya gold answer tidak bisa ditulis dari qrels.

Dua query, q0050 dan q0076, bahkan tidak punya evidence level 1/2 sama sekali
dan hilang dari set 83 task. Audit sebelumnya hanya memeriksa keberadaan
dokumen, bukan passage yang menjawab, sehingga celah ini lolos.

## Keputusan

1. **Tidak mengulang anotasi.** Dua ribu seratus empat puluh baris qrels lama
   tetap dipakai apa adanya.
2. **Addendum kurator** menambahkan 17 chunk Infobox dari corpus beku untuk 12
   query. Setiap baris mencatat:
   - `annotator: "curator"`
   - `annotation_rule: "curator-addendum-v1"`
   - `outside_pool: true` karena chunk tidak ada di pool
   - `curator_quote` berisi baris `Egg Groups` yang mendukung label
3. **Level disamakan.** Karena jawaban perbandingan baru lengkap setelah kedua
   Infobox digabung, aturan anotasi memberi label **1** pada keduanya, bukan 2.
   Semua 25 query multi-hop memakai level 1 di kedua sisi. Dua puluh label lama
   yang bernilai 2 diturunkan ke 1 agar satu query tidak mencampur "utama" dan
   "pendukung". Setiap perubahan ditandai
   `curator_level_fix: "curator-multihop-min-v1"`.
4. **Perbaikan flag.** q0057, q0062, q0085, dan q0099 sudah punya kedua Infobox
   berlabel 1, tetapi baris query-nya `answerable=false`. Flag diperbaiki tanpa
   menambah evidence.
5. **File terpisah.** `qrels-merged.jsonl` adalah gabungan qrels adjudikasi dan
   addendum. File asli tidak diubah.
6. **Gold answer memakai addendum.** Draft dibuat ulang hanya untuk query yang
   evidence-nya berubah, memakai hash evidence per task.
7. **Bukan anotasi ganda.** Addendum tidak boleh dilaporkan sebagai hasil dua
   anotator independen.

## Bukti

| Item | Nilai |
| --- | --- |
| Chunk addendum | 17 |
| Query terdampak | 12 |
| Semua chunk di luar pool | 17 |
| Draft abstain setelah perbaikan | 0 |
| Task gold answer | 85 (sebelumnya 83) |

Rincian per query dan kutipan evidence ada di
`artifacts/answers/curator-addendum.md`.

## Konsekuensi

- **Metrik retrieval A2** yang memakai qrels ini harus dilaporkan dua kali:
  pool-only (tanpa baris `outside_pool`) dan dengan addendum. Kalau tidak,
  semua retriever dihukum untuk chunk yang memang tidak pernah mereka lihat.
- **Gold answer** memakai qrels gabungan, karena tujuannya menilai jawaban, bukan
  retrieval.
- **Level 1 pada kedua sisi** berarti nDCG retrieval untuk 25 query multi-hop
  memakai gain label 1, bukan 2. Ini konsekuensi langsung dari aturan anotasi
  dan harus disebut kalau metrik dibandingkan dengan run sebelumnya.
- **Batas metode** harus ditulis di laporan: 12 query multi-hop memakai evidence
  kurator, bukan evidence hasil pool anotasi.
- Query `unanswerable` tetap 15 dan tidak masuk gold answer test, sehingga
  abstention tidak diukur pada set ini.
