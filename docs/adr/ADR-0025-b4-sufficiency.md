# ADR-0025 — B4: skor kecukupan evidence dan satu retry retrieval

**Status:** diterima (ditegaskan ulang 2026-12-13)
**Tanggal:** 2026-11-23

## Konteks

Spek B4 meminta *evidence sufficiency score*, *retrieval retry bounded*,
claim verifier, dan abstain. Sebelum ini `sufficiency` hanya flag di config dan
tidak dipakai; tidak ada skor maupun retry. Audit kode menemukan gap itu.

## Keputusan

1. **Skor memakai dua sinyal yang sudah tersedia**, tanpa memuat model tambahan:
   - kecocokan judul halaman korpus dengan pertanyaan (seluruh kata),
   - skor cross-encoder passage teratas.
2. **Rumus**: `reranker_top1` jika ada judul yang cocok, dan setengahnya jika
   tidak. Rentang 0 sampai 1.
3. **Ambang 0,6 dan satu retry**, memperbesar kandidat dua kali. Retry hanya
   terjadi kalau skor di bawah ambang dan reranker tersedia.
4. **Tidak ada early abstain dari skor.** Skor rendah hanya memicu retry;
   generator dan verifier tetap memutuskan. Ini menghindari false refusal pada
   pertanyaan yang tidak menyebut nama halaman, misalnya "guardian of Ilex
   Forest".
5. **Setiap prediksi mencatat** `sufficiency`, `sufficiency_titles`, dan
   `retried`; manifest mencatat ambang, faktor retry, dan jumlah retry.

## Anggaran retrieval kanonik

Berlaku sama untuk offline runner, `VariantEngine` B0-B4, dan pinned variant B5-B6:

| Tahap | Nilai |
| --- | --- |
| Chunking | heading untuk B2-B6 |
| Kandidat awal | 20 passage per subquery (`reranker.candidates`) |
| Kandidat retry | 40 passage (faktor 2, satu kali) |
| Evidence final | top-5, tidak diperbesar saat retry |
| Retry | maksimal satu, hanya jika skor < 0,6 dan reranker tersedia |
| Deduplikasi | berdasarkan `chunk_id`, sebelum rerank |
| Subquery | hasil planner dipertahankan apa adanya |
| Filter metadata | hanya B3-B6 |

Kedalaman internal dense dan BM25 mengikuti `configs/retrieval.*.yaml` dan tidak
diubah oleh retry; yang diperbesar hanya jumlah kandidat yang diminta ke
retriever. Skor leksikal di `retrieval/sufficiency.py` dipertahankan sebagai
diagnostik dan tidak lagi memicu retry atau abstain pada jalur resmi.

Run resmi lewat `pokerag-generate` memakai konfigurasi ladder. Setelan retrieval
di frontend hanya untuk demo, bukan sumber angka resmi.

## Bukti

Pada dev 30 query dengan B4:

| Metrik | Nilai |
| --- | --- |
| Query yang retry | 1 dari 30 |
| Skor minimum / median / maks | 0,494 / 0,988 / 0,999 |
| Jawaban berubah dibanding B4 sebelumnya | 0 dari 30 |
| Sitasi ke dokumen gold | 13 dari 30, sama |

Probe 10 query tentang Pokémon di luar korpus (Riolu, Togekiss, Palkia, dan
seterusnya) menunjukkan mengapa judul penting: "What type is Togekiss?" mendapat
skor reranker 0,936 karena halaman Togepi menyebut Togekiss di baris evolusi,
tetapi tidak ada halaman Togekiss. Faktor setengah menurunkannya ke 0,468,
sehingga retry terpicu. Tanpa faktor judul, kasus mention seperti ini lolos
sebagai "cukup".

## Konsekuensi

- Skor ini heuristik, bukan probabilitas terkalibrasi. Ambang 0,6 dipilih dari
  dev dan probe, bukan dari test.
- Pertanyaan yang tidak menyebut entitas, seperti "guardian of Ilex Forest",
  mendapat faktor setengah dan mungkin retry. Itu disengaja: retry murah,
  sedangkan abstain dini berisiko.
- Retry menambah latensi pada query yang skornya rendah. Faktor dua membatasi
  biaya dan tetap satu kali.
- Verifier masih memakai model yang sama, jadi A3 tetap harus melaporkan false
  accept dan false reject.

## Alternatif yang ditolak

- **LLM judge untuk kecukupan.** Lebih kuat, tetapi memuat generator sebelum
  reranker dilepas dan menambah satu panggilan untuk setiap query.
- **Abstain langsung saat skor rendah.** Menghemat satu panggilan, tetapi
  mengubah false refusal menjadi risiko nyata.
- **Skor leksikal sederhana.** Sudah dicoba: semua query unanswerable mendapat
  skor tinggi karena retrieval mengembalikan halaman mirip.
