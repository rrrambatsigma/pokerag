# ADR-0025 — SFT v2: split entity-disjoint dan bukti yang terikat

**Status:** diterima
**Tanggal:** 2026-12-12

## Konteks

Audit SFT v1 menemukan empat masalah:

1. `build_examples()` dipanggil sebelum `split_items()`, sehingga distractor
   train diambil dari seluruh pool dan 86 contoh train memuat evidence val.
2. Empat item evolusi merender klaim tahap kedua yang tidak ada di evidence.
3. Nilai evolusi dapat memuat entitas benchmark sekunder.
4. Payload reviewer dibangun terpisah dari contoh training sebenarnya.

## Keputusan

1. **Split entity sebelum item dan distractor.** Entity val tidak boleh muncul
   di pertanyaan, evidence, target, atau distractor train, dan sebaliknya.
2. **Benchmark exclusion mencakup entitas sekunder dan dokumen.** Core,
   Complex, dan dev identity masuk daftar larangan.
3. **Evolusi satu edge.** `facts_v2` hanya menerima klausa langsung
   `Entity/It evolves into ...`; regional, branching, dan subjek lain dilewati.
4. **Komposisi 100 item.** 80 single-fact (20 per jenis) dan 20 multi-fact
   (5 per kategori), tiga varian, total 300 contoh.
5. **Distractor per split.** Clean memakai distractor beda jenis, hard memakai
   near miss sejenis, abstain tidak memuat supporting fact.
6. **Gate pada contoh final.** JSON, schema, sitasi, claim-level citation
   binding, komponen jawaban, entity/displit leakage, duplikat, corpus-copy,
   prompt serving, dan truncation diperiksa pada chat-format final. Setiap
   kalimat answerable harus punya sitasi. Truncation gagal tertutup bila
   tokenizer tidak tersedia.
7. **Reviewer payload dari contoh final.** 50 item × 3 varian = 150 task,
   memakai evidence, urutan, dan target yang sama dengan training. Manifest
   hanya menyimpan hash exclusion, bukan daftar entity benchmark.
8. **Review dapat diterapkan.** `pokerag-sft apply-review` memvalidasi task
   hash, dataset kanonis, duplicate/foreign task, menolak ekspor parsial sebagai
   completed, mengganti target, menyalin ekspor asli, dan menghitung ulang hash.

## Konsekuensi

- SFT v1 tetap utuh di `data/sft/`; v2 ada di `data/sft/v2/`.
- Split v2 adalah 249 train dan 51 val contoh (83/17), bukan 258/42.
- Secondary evolution entities ikut masuk split membership; target evolution
  tidak boleh muncul di split lain.
- Payload reviewer dan daftar entity terlarang tetap gitignored.
- Klaim faithfulness tetap memerlukan review manusia; gate mekanis tidak
  membuktikan semantik.
- Status persetujuan dosen untuk data fakta dicatat di manifest dan belum
  dianggap selesai.
