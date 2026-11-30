# ADR-0024 — Temporal checking dan verifikasi berlapis untuk B6

**Status:** diterima
**Tanggal:** 2026-11-29

## Konteks

B6 sudah punya dua tool read-only, authorization, dan trace. Verifier B4 juga
sudah menerima `TOOL RESULTS`. Namun verifier itu masih model yang sama dengan
generator: ia bisa menyetujui jawaban yang menyebut revisi, tanggal, atau
generasi yang bertentangan dengan hasil tool. Authorization menjaga tool yang
boleh dipanggil, bukan kebenaran klaim di jawaban akhir.

Korpus ini menyimpan satu `revid` per dokumen. Jadi temporal checking di sini
berarti **konsistensi terhadap snapshot**, bukan perbandingan lintas waktu.

## Keputusan

1. **Checker deterministik, bukan LLM.** `pokerag.llm.temporal` mengekstrak
   klaim eksplisit dan membandingkannya dengan `tool_trace`.
2. **Klaim yang diperiksa:** `revid`/`revision`, tanggal ISO, dan generasi
   (`Generation I/II/III`, `Gen 1/2/3`, `Generasi ...`).
3. **Empat status:** `not_applicable`, `match`, `mismatch`, `unverified`.
   - `not_applicable`: tidak ada klaim temporal.
   - `match`: semua klaim cocok dengan tool result.
   - `mismatch`: ada klaim yang bertentangan.
   - `unverified`: ada klaim tetapi tidak ada tool result yang relevan.
4. **`mismatch` dan `unverified` tidak boleh lolos.** Keduanya memicu satu
   repair; kalau masih gagal, sistem abstain.
5. **Verifikasi berlapis.** `VerificationReport` menggabungkan verdict LLM,
   status temporal, dan konsistensi tool. `supported` hanya benar bila ketiganya
   lolos.
6. **Authorization summary.** Trace per query mencatat `calls`, `allowed`,
   `denied`, `failed`, `duplicate`, dan `budget_exhausted`.
7. **Tool call duplikat ditolak.** Nama+argumen yang sama tidak dieksekusi dua
   kali dalam satu query.
8. **Hasil masuk ke artefak.** `predictions.jsonl` dan `ChatMessage` memuat
   `temporal`, `verification`, dan `authorization`.
9. **Jawaban tool yang terstruktur dirender deterministik.** Untuk pertanyaan
   revisi/snapshot/generasi, jawaban final disusun dari tool result yang sukses,
   bukan diparafrase ulang oleh model. Model tetap memilih tool untuk pertanyaan
   umum; renderer hanya menutup celah model kecil yang menyebut angka salah.

## Konsekuensi

- Jawaban yang menyebut angka revisi/tanggal/generasi salah tidak bisa lolos
  hanya karena verifier LLM mengatakan “supported”.
- B4 tidak terpengaruh: temporal checker hanya diaktifkan saat `variant.tools`
  tidak kosong.
- Ekstraksi regex konservatif. Angka acak seperti “6 tipe” tidak dianggap klaim.
- Satu snapshot tidak punya histori; klaim “versi sebelumnya” tidak bisa
  diverifikasi dan harus menjadi `unverified` atau dihindari prompt.
- Jika model tidak memanggil tool padahal mengklaim hal temporal, sistem
  melakukan repair atau abstain. Ini bisa menurunkan jawaban benar secara
  kebetulan; itu trade-off yang disengaja.

## Angka A5 dev

Pada 15 query `dev_tools.jsonl` dengan Qwen 4-bit, embedder GPU, dan reranker
CPU:

| Metrik | B4 | B6 |
|---|---:|---:|
| tool selection | 0/15 | 15/15 |
| argument accuracy | 0/15 | 15/15 |
| execution success | 0/15 | 15/15 |
| temporal match | 0/15 | 14/15 |
| jawaban benar (manual) | 8/15 | 14/15 |
| abstain | 2/15 | 1/15 |

Ini hasil dev, bukan benchmark final. Satu query B6 abstain setelah verifier
menolak jawaban yang sebenarnya sudah didukung tool; kasus itu dicatat sebagai
kegagalan verifier, bukan disembunyikan.

## Alternatif yang ditolak

- **Hanya mengandalkan verifier LLM.** Tidak deterministik dan tidak cukup untuk
  klaim angka.
- **Menambah tool ketiga `temporal_check`.** Dua tool yang ada sudah memuat
  sumber kebenaran; menambah tool hanya menambah permukaan serangan.
- **Melonggarkan klaim tanpa tool.** Menyembunyikan halusinasi temporal.
- **Memblokir semua jawaban yang menyebut tahun.** Terlalu agresif; hanya pola
  revisi/tanggal/generasi eksplisit yang diperiksa.
