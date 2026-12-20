# ADR-0023 — B6 guarded agentic answers dengan tool read-only

**Status:** diterima
**Tanggal:** 2026-11-29

> **Catatan:** temporal checking dan verifikasi berlapis dilanjutkan di
> ADR-0024.

## Konteks

B6 menuntut agent dengan structured tool calling, authorization, temporal
checking, dan verified answer. `configs/ladder.yaml` sudah menyimpan nama
`document_version` dan `generation_check`, tetapi belum ada implementasi,
registry, trace, atau batas eksekusi. Tanpa authorization, model bisa meminta
tool apa pun; tanpa trace, klaim “tool dipanggil” tidak bisa diperiksa.

Parent B6 dipilih **B4**, bukan B5, supaya efek tool calling terisolasi dari
efek adapter. Kalau adapter B5 nanti tersedia, B6 di atas B5 dapat dijalankan
sebagai eksperimen tambahan.

## Keputusan

1. **Dua tool read-only.** `document_version` mengembalikan `revid`,
   `rev_timestamp`, snapshot, URL, dan atribusi untuk satu `doc_id`.
   `generation_check` mengembalikan generasi dari National Dex dan, bila diberi
   `claimed_generation`, menyatakan cocok/tidak.
2. **Katalog dokumen sebagai satu-satunya sumber.** `doc_id` valid hanya jika
   ada di `documents.parquet`. Tidak ada path, URL, SQL, shell, atau operasi
   tulis.
3. **Allowlist per varian.** Hanya tool di `variant.tools` yang boleh
   dieksekusi. Di luar itu `not_authorized`.
4. **Argumen divalidasi ketat.** Key yang tidak dikenal, tipe salah, `doc_id`
   yang tidak ada, dan `claimed_generation` di luar 1–3 ditolak.
5. **Loop dibatasi.** Maksimal 2 tool call per query, satu call per balasan.
   Setelah budget habis, model diminta menjawab tanpa tool; kalau tetap memanggil
   tool, sistem abstain.
6. **Hasil tool masuk ke verifier.** Verifier B4 menerima evidence dan
   `TOOL RESULTS`; klaim dari tool harus didukung hasil tool, klaim dari teks
   harus didukung evidence.
7. **Trace wajib.** Setiap call mencatat nama, argumen, authorized, ok, error,
   data, dan elapsed_ms di `predictions.jsonl` dan manifest. `pokerag-tools`
   menjalankan tool yang sama tanpa model untuk audit manual.
8. **Prompt B6 terpisah.** `configs/prompts/b6_system.txt` menjelaskan kontrak
   tool; prompt user tetap `grounded_user.txt` supaya evidence tetap bernomor.

## Konsekuensi

- B6 dapat dijalankan tanpa memberi model akses ke filesystem atau jaringan.
- `pokerag-api --variant B6` dan `pokerag-generate --variant B6` memakai agent
  yang sama; perbedaan hanya pada lapisan serving.
- Temporal checking berarti **konsistensi terhadap snapshot**: satu dokumen
  hanya punya satu `revid` di korpus ini. Ini bukan histori lintas revisi.
- Model 1.5B bisa gagal memilih tool. Parser harus ketat; kegagalan tool harus
  menghasilkan jawaban berbasis evidence atau abstain, bukan hasil karangan.
- Tool trace membuktikan tool dieksekusi, bukan bahwa model memahami hasilnya.
  Verifier dan human review tetap diperlukan.

## Alternatif yang ditolak

- **Tool bebas seperti shell/SQL.** Terlalu besar risikonya dan tidak diperlukan
  untuk dua pertanyaan B6.
- **Network fetch sebagai tool.** Membuka SSRF, konten tak tepercaya, dan
  ketergantungan eksternal; juga melanggar batas korpus.
- **Tanpa allowlist, hanya prompt.** Prompt bukan kontrol keamanan.
- **Loop tak terbatas sampai model puas.** Biaya tidak terkendali dan trace
  tidak bisa diaudit.
- **Memilih parent B5.** Mengacaukan efek adapter dengan efek tool; B4 adalah
  pembanding yang bersih.
