# Implementation Report — Annotation Readiness

**Tanggal:** 2026-12-12
**Main repo:** `~/projects/college/nlp/pokerag`, branch `feat/api-qwen`, HEAD `173fd65`
**Annotator repo:** `~/projects/college/nlp/pokerag-annotator`, branch `main`, HEAD `8cbcc31`
**Commit / push / deploy:** tidak dilakukan.

## 1. Status repository

Working tree kedua repo sudah kotor sebelum tugas ini. Perubahan pengguna tidak
dihapus atau di-revert.

### Main repo

File baru untuk pekerjaan ini:

- `scripts/audit_core_qrels.py`
- `scripts/build_complex_benchmark.py`
- `scripts/augment_complex_pool.py`
- `scripts/build_core_golden_qa.py`
- `tests/unit/test_qrels_adjudicated.py`
- `docs/annotation/core-qrels-audit.md`
- `docs/annotation/complex-validation.md`
- `docs/annotation/complex-pool.md`
- `docs/annotation/implementation-report.md`

File kode yang diubah:

- `src/pokerag/eval/qrels.py`

### Annotator repo

File baru:

- `tests/annotation-readiness.test.mjs`
- `scripts/strip-private-data.mjs`
- `docs/annotator-handoff.md`

File yang diubah:

- `src/answers/types.ts`
- `src/answers/state.ts`
- `src/answers/storage.ts`
- `src/answers/AnswersApp.tsx`
- `src/answers/answers.css`
- `src/pool/types.ts`
- `src/pool/state.ts`
- `src/pool/storage.ts`
- `src/pool/adjudicate.ts`
- `src/pool/PoolApp.tsx`
- `src/pool/pool.css`
- `src/home/HomeApp.tsx`
- `src/home/home.css`
- `package.json`
- `.gitignore`
- `README.md`
- `docs/annotation-rule.md`
- `docs/answers-task-format.md`

## 2. Audit Core Qrels

Sumber: `artifacts/answers/qrels-merged.jsonl`, `artifacts/answers/qrels-adjudicated.jsonl`, `artifacts/answers/qrels-curator-addendum.jsonl`, snapshot `pokerag-corpus-v2`.

| Item | Nilai |
|---|---:|
| Baris gabungan | 2.157 |
| Baris adjudikasi asli | 2.140 |
| Baris addendum kurator | 17 |
| Query summary | 100 |
| Answerable / unanswerable | 85 / 15 |
| Level 0 / 1 / 2 | 1.844 / 131 / 82 |
| Duplikat (query, chunk) | 0 |
| Chunk hilang | 0 |
| Doc ID / revid / offset mismatch | 0 / 0 / 0 |
| Query text mismatch | 0 |
| Pool hash unik | 1 (`d8ae071a36de…`) |

### Temuan

1. **Parser lama membuang graded relevance.** `src/pokerag/eval/qrels.py`
   membaca `relevance` dan mengabaikan `relevance_level`. Semua baris dengan
   `doc_id` dianggap relevan, sehingga 1.844 passage level 0 bisa masuk gold.
2. **Answerability passage tidak seragam.** Ada 12 query dengan summary
   `answerable=true` tetapi sebagian baris passage `answerable=false`.
   Total 262 baris passage diselaraskan.
3. **q0097** berstatus unanswerable dan punya satu passage level 1 dari halaman
   Aggron. Passage itu menyebut Garchomp sebagai pembanding Mega Evolution,
   bukan menyatakan tipe Garchomp. Level 1 dipertahankan, query tetap
   unanswerable.
4. **Multi-hop sudah lengkap.** 25 dari 25 punya evidence dari minimal dua
   dokumen. Tidak ada gap entitas.
5. **Golden QA cocok dengan qrels.** 85 task answerable tidak punya evidence
   yang hilang atau level yang berbeda.

Perbandingan kondisi multi-hop:

| Kondisi | Sebelum (audit lama) | Sesudah (terverifikasi) |
|---|---:|---:|
| Query tanpa passage relevan | 2 | 0 |
| Evidence hanya dari satu dokumen | 8 | 0 |
| Evidence dari minimal dua dokumen | 15 | 25 |
| Query answerable | 13 | 25 |
| Passage level 2 | 20 | 0 |

Angka "sebelum" berasal dari catatan audit sebelumnya. Angka "sesudah" dihitung
dari `qrels-merged.jsonl` saat ini. Semua multi-hop sekarang level 1.

### Perbaikan

- `read_export` sekarang memprioritaskan `relevance_level`, mendukung fallback
  `relevance`, dan menolak level di luar 0/1/2.
- Level 0 tidak masuk gold document.
- Query summary menentukan answerability; flag passage tidak lagi menimpa
  summary.
- `GoldSpan` menyimpan `level`; round-trip export/import mempertahankannya.
- Tiga regression test ditambahkan di `tests/unit/test_qrels_adjudicated.py`.
- View turunan dibuat tanpa mengubah artefak asli:
  - `artifacts/answers/qrels-normalized.jsonl`
  - `artifacts/answers/qrels-pool-only.jsonl` (2.140 baris)
  - `artifacts/answers/qrels-augmented.jsonl` (2.157 baris)

## 3. Validasi 20 Complex Questions

Manifest internal: `artifacts/complex/manifest.jsonl`.
Query buta: `pokerag-annotator/data/complex-queries.csv`.
Laporan: `docs/annotation/complex-validation.md`.

| Item | Nilai |
|---|---:|
| Query | 20 |
| Answerable | 17 |
| Unanswerable | 3 |
| Multi-document | 9 |
| Duplikat core/dev/SFT/few-shot | 0 |
| Overlap entitas SFT | 0 |

Komposisi:

- 4 comparison
- 4 sequential
- 4 constraints
- 4 temporal
- 4 unanswerability

### Penggantian kandidat

| ID | Kandidat awal | Validasi | Alasan |
|---|---|---|---|
| c0002 | Electrode vs Jolteon tanpa generasi | Diganti menjadi Generation III | Base Speed Electrode berubah setelah Gen VI |
| c0003 | Snorlax vs Steelix | Aggron vs Steelix | Snorlax adalah entitas SFT dan punya bobot Gigantamax |
| c0004 | Charizard vs Dragonite | Charizard vs Gyarados | Dragonite adalah entitas SFT |
| c0005 | Trapinch | Bagon | Flygon adalah entitas SFT; Salamence lead cukup untuk rantai dan tipe |
| c0007 | Pichu | Igglybuff | Pichu adalah entitas SFT |
| c0008 | Ralts dengan kualifikasi Gen III | Ralts tanpa kualifikasi Gen III | Lead chunk tidak memuat tabel evolusi per generasi |
| c0010 | Charmander | Treecko | Charmander adalah entitas SFT; Treecko mempertahankan kasus negatif |
| c0011 | Dragonite | Salamence | Dragonite adalah entitas SFT |

c0019 dipertahankan sebagai **false premise yang bisa dikoreksi**. Eevee tidak
evolve ke Jolteon lewat level; jawabannya Thunder Stone dan base Speed 130.
Karena korpus mendukung koreksi dan fakta kedua, query ini tidak dihitung
unanswerable.

## 4. Complex Qrels Pool

Perintah:

```bash
uv run pokerag-eval pool \
  --queries ../pokerag-annotator/data/complex-queries.csv \
  --out-dir artifacts/complex/pool \
  --depth 10 --seed 7 --strategy heading --device cuda
uv run python scripts/augment_complex_pool.py
```

| Item | Nilai |
|---|---:|
| Pool-only | 408 passage |
| Curator additions | 12 passage |
| Augmented | 420 passage |
| Query | 20 |
| Passage per query min / mean / max | 16 / 21,0 / 26 |
| Query yang butuh tambahan | 7 |

Tambahan curator: c0001 (2), c0002 (1), c0004 (2), c0009 (2), c0011 (2),
c0012 (2), c0019 (1).

Payload anotator: `pokerag-annotator/public/data/complex-pool.json`. Isinya
hanya `query_id`, `query`, dan chunk. Tidak ada metode, rank, label, atau
jawaban.

Provenance internal: `artifacts/complex/pool/pool_sources.jsonl`,
`pool-sources-augmented.jsonl`, `curator-additions.json`,
`evidence-availability.json`.

## 5. Core Golden QA 100

Artefak: `artifacts/answers/core-golden-qa.json`,
`pokerag-annotator/public/data/answers/core-golden-qa.json`.

| Item | Nilai |
|---|---:|
| Task | 100 |
| Answerable | 85 |
| Unanswerable | 15 |
| Evidence cocok qrels | 100% |
| Draft abstain pada task answerable | 0 |
| Task dengan curator review | 12 |

15 query unanswerable memakai `corpus_check` privat. q0097 menampilkan satu
passage level 1 sebagai partial evidence.

## 6. Annotator UI

- Homepage punya tepat 5 kartu. Core Qrels hijau Done, Complex Golden QA merah
  Blocked, tiga lainnya netral.
- `/qrels.html?dataset=core|complex` memakai pool terpisah dan progress key
  terpisah.
- Complex Qrels punya kontrol kecukupan evidence: cukup, sebagian, tidak cukup,
  perlu review.
- `/answers.html?task=test&dataset=core` memuat 100 task.
- Draft disembunyikan sampai **Reveal draft**.
- Accept, Edit, Flag tersedia. Flag wajib alasan.
- Query unanswerable punya panel pemeriksaan korpus dan tombol konfirmasi
  abstain atau tandai answerable.
- Evidence curator wajib dicentang sebelum Accept/Edit.
- `/answers.html?task=test&dataset=complex` menampilkan status Blocked.
- Adjudikasi menolak impor dataset berbeda, mendukung answerability final dan
  semantic equivalence manual, dan menahan gold final bila flag belum diputus.
- SFT Review tetap 150 contoh dengan catatan bukan prioritas.
- Core curator review tersedia sebagai scope terpisah: 12 query, 17 passage,
  progress dan ekspor sendiri (`public/data/curator-review.json`). Hasilnya
  hanya menambahkan label pada 17 passage curator; ia tidak mengganti 2.040
  label Core dan tidak menetapkan ulang answerability Core.

## 7. Test dan build

| Perintah | Hasil |
|---|---|
| `cd pokerag && uv run pytest` | 190 tes lulus |
| `cd pokerag-annotator && npm test` | 45 tes lulus |
| `cd pokerag-annotator && npx tsc --noEmit` | lulus |
| `cd pokerag-annotator && npm run build` | lulus |
| `cd pokerag-annotator && npm run build:public` | lulus, payload privat dihapus |

Verifikasi UI lokal:

- Homepage: 5 kartu.
- Complex Qrels: 0/20 query, 0/420 passage, sufficiency bar tampil.
- Core Golden QA: 0/100, 100 rail, panel unanswerable tampil, draft tersembunyi.
- Complex Golden QA: Blocked.
- SFT: 50 grup fakta, catatan deferral tampil.

## 8. Kontaminasi benchmark yang diketahui

q0005 dan q0009 pernah dipakai saat mengembangkan planner/verifier B4
(`ADR-0018`). Itu diketahui dan tidak dihapus dari core. Complex benchmark
adalah held-out terpisah, tetapi q0005/q0009 tidak boleh dipakai sebagai few-shot
atau pemilihan threshold.

## 9. Pembagian kerja setelah handoff

| Tugas | Status | Personel |
|---|---|---|
| Core Qrels | Done, koreksi terarah saja | anotasi lama dipertahankan |
| Complex Qrels | siap, pool beku | 2 anotator + 1 adjudikator |
| Core Golden QA | siap | 2 anotator + 1 adjudikator |
| Complex Golden QA | Blocked | 2 anotator + 1 adjudikator setelah Complex Qrels |
| SFT Review | ditunda | 1 reviewer |

Complex Qrels dan Core Golden QA bisa berjalan paralel.

## 10. Blocker dan follow-up

- Complex Golden QA tetap diblokir sampai Complex Qrels diadjudikasi.
- Gold final Core Golden QA belum ada; task baru siap dianotasi.
- Core Qrels addendum tetap berstatus curator, bukan double-annotated. Review
  relevansi eksplisit tersedia lewat scope terpisah
  `/qrels.html?dataset=core&scope=curator` (12 query, 17 passage, progress dan
  ekspor sendiri). Checkbox pada 12 task Golden QA hanya menandai bahwa evidence
  sudah dibaca, bukan pengganti adjudikasi relevansi.
- SFT audit belum dikerjakan: distractor lintas split, fakta evolusi yang tidak
  ada di evidence, dan efek adapter pada verifier masih terbuka.
- `public/data/pool.json` adalah teks korpus dan tidak boleh dipublikasikan tanpa
  proteksi. `npm run build` masih menyalinnya ke `dist`; gunakan
  `npm run build:public` sebelum deploy.
- Parser lama sudah diperbaiki, tetapi production evaluation harness belum
  dijalankan ulang pada test 100 query.

## 11. Reproduksi

```bash
cd ~/projects/college/nlp/pokerag
uv run python scripts/audit_core_qrels.py
uv run python scripts/build_complex_benchmark.py
uv run pokerag-eval pool \
  --queries ../pokerag-annotator/data/complex-queries.csv \
  --out-dir artifacts/complex/pool \
  --depth 10 --seed 7 --strategy heading --device cuda
uv run python scripts/augment_complex_pool.py
uv run python scripts/build_core_golden_qa.py
uv run python scripts/build_curator_review.py
```

## 12. Deployment

Build lokal:

```bash
cd ~/projects/college/nlp/pokerag-annotator
npm run dev
```

Build publik yang aman:

```bash
npm run build:public
```

Perintah itu menghapus dari `dist`:

- `data/answers/`
- `data/pool.json`
- `data/complex-pool.json`
- `data/curator-review.json`

Situs publik harus memakai impor manual atau Cloudflare Access. Jangan mengunggah
`dist` dari `npm run build` apa adanya.

## 13. Path payload anotasi

| Tugas | Path |
|---|---|
| Complex Qrels | `pokerag-annotator/public/data/complex-pool.json` |
| Core Golden QA | `pokerag-annotator/public/data/answers/core-golden-qa.json` |
| SFT Review | `pokerag-annotator/public/data/answers/sft.json` |
| Core curator review | `pokerag-annotator/public/data/curator-review.json` |
| Complex qrels internal | `pokerag/artifacts/complex/pool/pool-augmented.jsonl` |
| Complex manifest | `pokerag/artifacts/complex/manifest.jsonl` |


## 14. Follow-up: annotation integrity hardening

### Validasi impor adjudikasi

- Qrels: `validateExport` dan `validatePair` menolak annotator sama, dataset/hash
  salah, passage/task/query hilang, ID duplikat/asing, relevance di luar 0/1/2,
  status todo, sufficiency kosong, flag `other` tanpa note, dan `needs_review`
  tanpa alasan.
- Golden QA: `validateTestExport` dan `validateTestPair` menolak hal yang sama,
  termasuk flag tanpa alasan valid, review curator yang belum selesai, dan
  answerability yang belum dipilih pada task unanswerable.
- Ekspor parsial tetap bisa disimpan untuk progres, tetapi adjudikasi hanya
  menerima ekspor lengkap.

### Completion Complex Qrels

- Query selesai hanya jika semua passage berlabel, sufficiency dipilih, dan
  detail flag wajib terisi.
- Progress counter, next-unfinished, status ekspor, dan peringatan partial
  memakai aturan yang sama.
- `partial`, `none`, dan `needs_review` tidak otomatis berarti corpus
  unanswerable.

### Adjudikasi Qrels

- Daftar query adjudikasi menggabungkan relevance dispute, sufficiency dispute,
  evidence flag, dan query yang hanya punya sengketa sufficiency.
- Resolution sufficiency punya note.
- Ekspor final membawa dataset pada semua baris, `annotator_levels`,
  `annotator_sufficiency`, `annotator_evidence_flags`, final sufficiency, dan
  resolution note.
- `validateFinalQrels` menolak `needs_review` dan baris final yang belum lengkap.

### Golden QA

- Final export membawa identitas, status, jawaban, answerability, flag, dan note
  dari kedua anotator, plus resolution note dan semantic equivalence.
- Answerability berbeda tetap dianggap disagreement.
- Abstain kanonik wajib `unanswerable`; `unanswerable` wajib abstain kanonik.
- Flag evidence kurang/bertentangan tidak boleh ditutup dengan jawaban
  non-abstain tanpa resolution note. Status `pending_curator` disediakan.
- Accept dan Edit memerlukan **Reveal draft**, termasuk shortcut keyboard.

### Curator review

- Scoped review tetap 12 query dan 17 passage, dengan progress dan ekspor sendiri.
- Hasilnya hanya menambahkan label pada passage curator, tidak mengganti 2.040
  label Core dan tidak menetapkan ulang answerability Core.
- `curator-review.json` masuk daftar berkas impor di panduan anotator.

### Mode publik sementara

Untuk round anotasi, tiga payload Qrels dipublikasikan sementara:
`pool.json`, `complex-pool.json`, dan `curator-review.json`. Guard edge masih
memblokir `/data/answers/*`. Sebelum rilis final: hapus tiga file pool dari
repo, kembalikan `PRIVATE_PATHS` di `functions/data/_middleware.js`, push ulang,
dan purge cache Cloudflare.

### Build publik

`npm run build:public` diverifikasi. `dist/data` hanya berisi `index.json`; tidak
ada `answers/`, `pool.json`, `complex-pool.json`, atau `curator-review.json`.
Sebagai lapisan kedua, `functions/data/_middleware.js` memblokir path payload
privat di Cloudflare Pages edge. Verifikasi live: semua path tersebut
mengembalikan 404, sedangkan `/data/index.json` tetap 200.

### Test

45 tes Node lulus. 190 tes Python tetap lulus. `tsc` dan `build:public` lulus.

### Semantik answerable

Pada Complex Qrels, `answerable` adalah pool sufficiency, bukan corpus
answerability. Nilai `false` tidak boleh dipakai sebagai ground truth bahwa
korpus tidak memuat jawaban. Final evaluation dataset wajib menjalankan
corpus-level answerability validation. Locked queries dan relevance tidak
diubah.

### Follow-up di luar tugas ini

- Graded nDCG dan evaluasi augmented qrels.
- Semantic overlap antara temporal Core dan Complex queries.
- Keterbatasan lexical unanswerability checks.
- Audit SFT dan prior test contamination.
