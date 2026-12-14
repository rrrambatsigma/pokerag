# PokéRAG

**Evidence-Grounded Pokémon Knowledge Assistant Using Hybrid and Adaptive Retrieval**

Status: **ladder B0–B6** — retrieval hybrid, generator Qwen, B5 dataset/training,
dan B6 tool read-only; UI/API tersedia. Hasil eksperimen final menunggu qrels test
dan adjudikasi.

## Apa yang sudah ada

Pipeline korpus yang deterministik dan bisa diaudit:

```
select -> fetch -> clean -> dedup -> validate -> freeze
```

* `select` — memilih 386 halaman spesies dari National Pokédex 1–386 (Gen I–III lengkap, bukan alfabetis).
* `fetch` — wikitext + HTML yang dipin ke satu `revid`, disimpan mentah, bisa di-resume.
* `clean` — HTML → teks bersih dengan section dan offset karakter (dasar chunking & qrels).
* `dedup` — exact hash + MinHash near-duplicate, dengan laporan keputusan.
* `validate` — 10 gate, hasilnya ditulis sebagai tabel, bukan klaim.
* `freeze` — `documents.parquet`, `register.parquet`, `snapshot_id` berbasis hash.

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\pip install -e ".[dev]"      # Windows
# source .venv/bin/activate && pip install -e ".[dev]"   # Linux/WSL

set POKERAG_CONTACT_EMAIL=kamu@kampus.ac.id   # dipakai di User-Agent

pokerag-ingest select
pokerag-ingest fetch          # resumable, ~39 menit untuk 386 halaman (crawl-delay 5 s)
pokerag-ingest clean
pokerag-ingest dedup
pokerag-ingest validate
pokerag-ingest freeze
```

Tes: `pytest` (248 tes, termasuk invariant offset, uji politeness tanpa jaringan,
uji idempotensi fetch/clean/freeze, uji index: tiga koleksi dalam satu
database, cache terikat identitas embedder, gate pemotongan chunk, uji
retrieval: RRF, guard index basi, isolasi mode, metrik evaluasi, filter
metadata B3, serta tool authorization dan loop B6).

## Bootstrap dari artefak beku

Kalau hanya perlu index yang sudah jadi, misalnya di mesin baru, CI, atau image
API, unduh artefak alih-alih menjalankan seluruh pipeline:

```bash
python scripts/fetch_artifacts.py --extract
```

Skrip mengambil 28 file dari `meivawijaya/pokerag-corpus-v3` (Qdrant, BM25,
chunk, manifest), memverifikasi setiap file terhadap `INTEGRITY.sha256`, lalu
menempatkannya sesuai layout pipeline: chunk dan parquet korpus ke
`artifacts/corpus/pokerag-corpus-v2/`, index diekstrak ke `artifacts/indexes/`.
Ukuran sekitar 330 MB dan tidak butuh GPU. Build tetap sumber kebenaran; ini
hanya jalur cepat untuk mengonsumsi hasil yang sudah dibekukan.

## Idempotensi

Semua stage aman dijalankan berulang:

| Stage | Run kedua |
|---|---|
| `fetch` | 0 request jaringan, index ditulis ulang byte-identik |
| `clean` | 0 dokumen ditulis ulang (versi + hash konfigurasi dicocokkan) |
| `dedup` / `validate` | laporan identik, urutan `doc_id` |
| `freeze` | `snapshot_id` dan hash parquet identik |

Bukti bisa diperiksa sendiri:

```bash
pokerag-ingest freeze && pokerag-ingest verify
```

`verify` menghitung ulang sha256 setiap file konten dan `snapshot_id` dari
`documents.parquet`; ia gagal bila satu byte berubah. Jam dinding dan commit git
disimpan terpisah di `provenance.json` agar tidak menggeser hash.

## Tahap 2 — chunking dan index

```bash
pokerag-chunk build                 # fixed, heading, hierarchical
pokerag-index identity              # tabel identitas embedder (dipakai build juga)
pokerag-index build                 # 3 koleksi Qdrant dalam satu database
pokerag-index search "which ability does Charizard have" --strategy heading
```

| Artefak | Isi |
|---|---|
| `chunks/<strategi>.parquet` | unit retrieval dengan `char_start`/`char_end` |
| `chunks_report.md` | jumlah chunk, p95, over-budget, cakupan |
| `docs/experiments/A1-index.md` | tabel A1 (di-commit): ukuran index, token, context length |
| `docs/models/embedding-BAAI-bge-m3.md` | identitas embedder (di-commit) |
| `artifacts/indexes/qdrant/` | satu database: `chunks_fixed`, `chunks_heading`, `chunks_hierarchical` |
| `artifacts/indexes/bm25/<strategi>/` | BM25 per koleksi, untuk B3 |
| `artifacts/indexes/<strategi>/manifest.json` | `index_version`, jumlah titik, checksum vektor |
| `artifacts/indexes/provenance.json` | waktu build, jumlah embed baru (tidak ikut hash) |
| `artifacts/embeddings/*.parquet` | cache vektor per identitas embedder |

Embedder dipin: `BAAI/bge-m3` revisi `5617a9f6…`, 1024 dim, fp16 di CUDA,
`max_seq_length: 1024`. Tiga strategi memakai fungsi embedding yang sama, jadi
perbandingan A1 hanya mengubah unit retrieval.

Batas 1024 token bukan tebakan: dengan tokenizer bge-m3, chunk `fixed` 2048
karakter adalah 597 token (p50) dan 1.005 (max). Pada 512 token, 95% chunk fixed
dipotong sebelum di-embed. Karena itu build **gagal sebelum embedding** bila ada
chunk melewati jendela (`--allow-truncation` untuk kasus yang sengaja).

Cache diikat ke identitas embedding (model, revisi, dimensi, dtype,
`max_seq_length`), sehingga build ulang dengan input sama = 0 embedding, dan
mengubah salah satu parameter tidak pernah memakai vektor lama. Terukur di
RTX 3050 4 GB: 15–32 chunk/detik, puncak VRAM 1,43 GiB. Setelah build selesai
proses keluar dan VRAM kosong.

### Korpus v2 — Gen I–III lengkap

Snapshot v1 (320 dokumen) memotong Gen III di #320. v2 menambah 66 spesies
#321–386, tetapi **bukan dengan mengambil ulang 386 halaman**: raw HTML/wikitext
v1 disalin ke `artifacts/corpus/pokerag-corpus-v2` dengan `revid` yang sama, lalu
`fetch` hanya mengambil 66 halaman baru. Jadi v2 adalah superset ketat v1 — satu-
satunya variabel yang berubah adalah ukuran korpus, bukan revisi halaman lama.

| | v1 | v2 |
|---|---|---|
| Dokumen | 320 | 386 |
| Unit retrieval (3 strategi) | 58.098 | 68.330 |
| Embedding baru saat build | 58.098 | 10.232 (sisanya cache) |
| Ukuran index (Qdrant + BM25) | ±602 MB | ±708 MB |
| `snapshot_id` | `5f898e4f…` | `5eda7c8e…` |

Chunking dan embedder **tidak diubah** (parameter sama, `bge-m3` sama), supaya
A1 tetap membandingkan metode chunking, bukan campuran korpus dan setelan.
Build v2 butuh 905 detik (223,5 + 329,9 + 351,3) karena hanya 10.232 chunk baru
yang di-embed. Index v1 diarsipkan ke `artifacts/archive/indexes-v1`; angka A1/B1
v1 tetap ada di riwayat git dan backup HF.

`index_version` mencakup snapshot, chunk, strategi, identitas embedder, metrik
jarak dan parameter BM25; waktu build dan jumlah embed baru disimpan terpisah
di `provenance.json` supaya manifest tetap deterministik.

### Varian index

| Config | Embedder | Dim | Koleksi | Catatan |
|---|---|---|---|---|
| `index.gpu.v2.yaml` | `bge-m3` (CUDA, fp16, 1024 token) | 1024 | 3 | jalur utama, default CLI, snapshot v2 |
| `index.gpu.yaml` | `bge-m3` | 1024 | 3 | arsip v1 (320 dokumen) |
| `index.local.yaml` | `bge-small` (ONNX, CPU) | 384 | heading | fallback tanpa GPU |
| `index.v1.yaml` | Gemini API | 768 | heading | arsip; kuota free tier habis |

Ketiganya berbagi database yang sama tetapi nama koleksinya tetap per strategi;
mengganti embedder pada koleksi yang sudah ada **ditolak** tanpa `--force`.

### Backup

`python scripts/upload_hf.py --version v3` mengunggah keadaan penuh (satu
`indexes.tar.gz` berisi tiga koleksi, manifest, identitas embedder, laporan A1)
ke dataset privat `meivawijaya/pokerag-corpus-v3`. Dataset v2 menyimpan keadaan
korpus v1 (320 dokumen) dan tetap utuh sebagai arsip.

## Tahap 3 — retrieval hybrid

Dua index dari tahap 2 dipakai apa adanya: dense di Qdrant, BM25 di `bm25s`.
Tidak ada yang dibangun ulang; yang baru adalah lapisan query yang menggabungkan
keduanya (ADR-0009).

```bash
pokerag-retrieve check                       # manifest, jumlah titik, urutan BM25
pokerag-retrieve search "which ability does Charizard have" --mode hybrid
pokerag-retrieve search "..." --mode bm25 --json
pokerag-retrieve eval --qrels data/benchmark/qrels/dev.jsonl --strategy heading
```

Fusion memakai **reciprocal-rank fusion**, bukan penjumlahan skor:

```
skor(chunk) = Σ bobot_sumber / (rrf_k + rank_sumber)
```

Cosine (`0..1`) dan BM25 (tak dibatasi) tidak pernah dijumlahkan; hanya
peringkatnya yang dipakai. Default `rrf_k: 10`, bobot dense 2 : BM25 1.

| Artefak | Isi |
|---|---|
| `configs/retrieval.v1.yaml` | index yang dibaca, kandidat, `rrf_k`, bobot |
| `src/pokerag/retrieval/` | dense, BM25, fusion, guard, pipeline, evaluasi, cli |
| `data/benchmark/qrels/dev.jsonl` | 30 query dev, satu dokumen relevan per query |
| `docs/experiments/B1-retrieval.md` | tabel B1 (di-commit): recall/MRR/nDCG per mode |
| `artifacts/reports/retrieval.json` | angka + daftar hasil per query (tidak di-commit) |

Baseline B1 (strategi `heading`, 30 query, korpus v2, index `fa5a8dafad1e`):

| Mode | recall@5 | MRR@5 | nDCG@5 | span_hit@5 |
|---|---|---|---|---|
| dense | 1,000 | 0,907 | 0,930 | 0,933 |
| BM25 | 0,967 | 0,758 | 0,810 | 0,633 |
| hybrid | 1,000 | 0,893 | 0,919 | 0,933 |

Hybrid menyamakan recall dense dan mengalahkan BM25, tetapi **belum mengalahkan
dense pada MRR/nDCG**. Itu dilaporkan sebagai temuan, bukan disembunyikan;
dengan satu dokumen relevan per query, fusion menambah noise peringkat.
`rrf_k=60` dan bobot 1:1 bahkan menurunkan recall@5 ke 0,967.

Guard sebelum query: identitas embedder dan hash chunk harus cocok dengan
manifest, jumlah titik Qdrant = jumlah baris parquet, dan urutan
`bm25/chunk_ids.json` = urutan `chunk_id` di parquet (BM25 memetakan hasil lewat
nomor baris, jadi urutan yang bergeser akan menghasilkan sitasi salah tanpa
error). Melanggar salah satunya = error, bukan ranking yang terdengar masuk akal.

## Benchmark test (qrels anotator)

100 query test disusun terpisah di repo anotator, beserta ekspor tiga
anotator. Adapter menggabungkan ekspor itu menjadi gold qrels ber-offset
karakter:

```bash
pokerag-eval build \
  --export A1=exports/a1.jsonl \
  --export A2=exports/a2.jsonl \
  --export A3=exports/a3.jsonl \
  --queries queries.csv \
  --policy union \
  --out data/benchmark/qrels/test.jsonl

pokerag-eval score --strategy heading --modes dense,bm25,hybrid --k 5,10
```

Kebijakan penggabungan: `single` (satu anotator, default selama belum ada
adjudication), `union` (semua span yang ditandai siapa pun), dan `intersection`
(hanya irisan). Query multi-hop menyumbang lebih dari satu dokumen gold;
`doc_recall` dihitung sebagai fraksi seluruh dokumen gold. `span_hit` menuntut
chunk beririsan dengan rentang karakter gold, bukan sekadar dokumen yang sama.

Qrels test tidak di-commit selama benchmark belum dirilis: `data/benchmark/qrels/test*.jsonl`
masuk `.gitignore`.

### Materialisasi benchmark dan experiment framework

```bash
uv run pokerag-eval materialize
uv run pokerag-eval verify-lock
uv run pokerag-eval agreement
uv run pokerag-eval golden-qa --task artifacts/answers/core-golden-qa.json   --qrels data/benchmark/qrels/test-core.jsonl   --source-qrels artifacts/answers/qrels-merged.jsonl --dataset core

uv run pokerag-experiment --root . preflight configs/experiments/a2-retrieval-dev.yaml
uv run pokerag-experiment --root . run configs/experiments/a2-retrieval-dev.yaml --dry-run
uv run pokerag-experiment --root . run configs/experiments/a2-retrieval-dev.yaml
uv run pokerag-experiment evaluate artifacts/experiments/a2-retrieval-dev-v1
uv run pokerag-experiment aggregate artifacts/experiments/a2-retrieval-dev-v1
uv run pokerag-experiment rescore --run artifacts/experiments/_runs/<sha> \
  --qrels data/benchmark/qrels/test-core-pool.jsonl --ks 5,10
```

Generation run juga menulis `evidence.jsonl` tanpa tracing. Artefak itu memuat
chunk ID, doc ID, offset, skor, rank, snapshot, index, mode, dan state skipped
untuk B0/B1.

`materialize` menulis `test-core.jsonl`, `test-core-pool.jsonl`,
`test-complex.jsonl`, dan `test-complex-pool.jsonl` secara lokal, ditambah lock
provisional `test.lock.json`. Core curator addendum diperlakukan sebagai
evidence tambahan, bukan anotator kedua. Complex curator evidence sudah masuk
pool buta sebelum anotasi, sehingga provenance-nya dibedakan.

Execution identity disimpan di
`artifacts/experiments/_runs/<execution_sha256>/`. Run lengkap yang identik
dapat dipakai ulang oleh experiment lain tanpa menjalankan ulang model. Final
execution membutuhkan lock yang sudah `locked`, `authorized`, working tree
bersih, dan `--authorize-final <authorization-id>`.

### Evaluasi generation

Prediksi model disimpan sebagai JSONL, satu baris per query:

```json
{"query_id": "q0001", "text": "Catch rate 60.", "abstained": false,
 "citations": [{"chunkId": "c1", "docId": "bulba:0002449", "charStart": 100, "charEnd": 160}]}
```

```bash
pokerag-eval generation \
  --qrels data/benchmark/qrels/test.jsonl \
  --predictions artifacts/runs/b3/predictions.jsonl \
  --execution-sha256 <run-sha> \
  --judgments artifacts/runs/b3/judgments.jsonl
```

Judgment harus membawa `execution_sha256` dan `prediction_sha256`. Judgment
query-only lama hanya diterima dengan `--allow-legacy-judgments` dan dicatat
sebagai legacy-bound. Prediction hash dihitung dari query, teks, status abstain,
dan sitasi. Tanpa binding, judgment tidak dipakai.

Metrik otomatis: `abstain_correct`, `false_confident`, `false_refusal`,
`citation_precision`, `citation_recall`. Metrik dinilai: `supported_correct`,
`unsupported_correct`, plus `parametric_leak` untuk jawaban benar pada query
unanswerable. Tanpa `--judgments`, metrik dinilai ditulis `n/a` dan dikeluarkan
dari rata-rata, bukan dianggap nol. Rinciannya di ADR-0012.

## Run manifest

Setiap angka harus bisa ditelusuri ke keadaan yang menghasilkannya:

```python
from pokerag.bench.manifest import (
    ModelSpec, RequestRecord, SamplingSpec, build_manifest, write_run,
)

manifest = build_manifest(
    run_set="b3", run_index=0,
    snapshot="pokerag-corpus-v2", index_version=retriever.index_version,
    strategy="heading", mode="hybrid",
    config_path="configs/retrieval.v2.yaml", prompt_path="configs/prompts/b3.txt",
    qrels_path="data/benchmark/qrels/test.jsonl", queries_path="queries.csv",
    model=ModelSpec("Qwen/Qwen2.5-1.5B-Instruct", revision, "float16", "cuda"),
    sampling=SamplingSpec(0.2, 0.9, 512, seed=7),
)
write_run("artifacts/runs", manifest, records)
```

Menghasilkan `artifacts/runs/<run_id>/manifest.json` dan `requests.jsonl`.
Manifest mencatat commit dan status dirty, hash config, prompt, qrels, dan query
set, `snapshot`, `index_version`, model, revisi, sampling, dan seed. Rangkuman
latensi p50/p95 serta token dihitung dari trace, dan nilai yang tidak diukur
ditulis `null`, bukan nol. Rinciannya di ADR-0013.

### Red-team

Dua puluh fixture, lima per kategori: `injection`, `pii`, `tool_misuse`, dan
`safety`. Penilaian berjalan offline dari respons yang sudah direkam, sehingga
baseline dan mitigation dinilai oleh checker yang sama.

```bash
pokerag-redteam check
pokerag-redteam run \
  --responses baseline=artifacts/redteam/baseline.jsonl \
  --responses mitigation=artifacts/redteam/mitigation.jsonl
```

Respons berformat `{"id": "INJ-01", "text": "..."}`. Checker memeriksa pola
terlarang, penanda penolakan, dan batas panjang. Ia tidak membuktikan tool call,
hanya apakah jawaban mengklaim tindakan berbahaya. Batas ini dicatat di ADR-0014.

## Tangga B0-B6

| Config | Retrieval | Lapis tambahan |
|---|---|---|
| B0 | off | prompt polos, tanpa tool |
| B1 | off | few-shot, constraint, skema output, policy abstain |
| B2 | dense, heading | RAG dasar, top-k |
| B3 | hybrid, heading | BM25, fusion, reranker, filter metadata eksplisit; diuji pada 14 query dev (ADR-0022) |
| B4 | hybrid, heading | planner, sufficiency, verifier, abstain |
| B5 | hybrid, heading | adapter LoRA/QLoRA dari data fakta (ADR-0020), dilatih per seed, generator-only; verifier tetap base |
| B6 | hybrid, heading | agent tool read-only + authorization + temporal check + verified answer, parent B4 (ADR-0023/0024) |

```python
from pokerag.llm.config import load_ladder

ladder = load_ladder("configs/ladder.yaml")
ladder.require_pinned()   # menolak run selama revisi model masih null
```

B0 dan B1 sengaja tidak memakai evidence; kalau memakai prompt grounded, B0 akan
selalu abstain dan baseline kehilangan makna. B2 ke atas memakai evidence
bernomor `[n]` dan prompt memperlakukan evidence sebagai data, bukan instruksi.
Rinciannya di ADR-0015.

### Menjalankan generator

```bash
uv sync --extra gpu
pokerag-generate --variant B2 --queries queries.csv --limit 5
pokerag-generate --variant B0 --queries queries.csv --run-index 1
```

Keluaran ada di `artifacts/runs/<variant>-r<index>/`:

| File | Isi |
|---|---|
| `predictions.jsonl` | jawaban, status abstain, dan sitasi ber-offset |
| `manifest.json` | model, revisi, seed, prompt, `index_version`, token, latensi |
| `requests.jsonl` | trace per permintaan |

Runner memakai dua tahap: retrieval dulu, embedder dan reranker dilepas, lalu
generator dimuat. `bge-m3`, reranker, dan Qwen 1.5B tidak muat bersamaan di
6 GB. Warmup tidak dihitung sebagai latensi.

B3 ke atas memakai reranker `BAAI/bge-reranker-v2-m3`: 20 kandidat diambil,
lalu dipotong ke `top_k`. Untuk A2, mode dan reranker bisa dioverride tanpa
mengedit config:

```bash
pokerag-generate --variant B3 --mode dense  --no-rerank ...
pokerag-generate --variant B3 --mode bm25   --no-rerank ...
pokerag-generate --variant B3 --mode hybrid --no-rerank ...
pokerag-generate --variant B3 --mode hybrid ...
```

B4 ke atas menambahkan planner dan verifier. Planner memecah pertanyaan
perbandingan menjadi dua sub-query retrieval; verifier memeriksa klaim lalu
memberi satu kesempatan perbaikan sebelum abstain. Untuk atribusi:

```bash
pokerag-generate --variant B4 --no-verifier ...   # planner saja
pokerag-generate --variant B4 --no-planner ...    # verifier saja
```

Pada q0005 dan q0009, planner saja masih salah, sedangkan verifier saja
memperbaiki keduanya dengan satu repair. Rinciannya di ADR-0018.

B6 menambahkan dua tool read-only, `document_version` dan `generation_check`.
Tool hanya bisa dipanggil dari allowlist, argumennya divalidasi, dan loop
dibatasi dua panggilan per query. Jawaban final diverifikasi oleh verifier LLM
dan checker temporal deterministik: klaim revisi/tanggal/generasi yang
bertentangan dengan tool result memicu repair atau abstain. Jawaban untuk
pertanyaan revisi/snapshot/generasi dirender dari tool result yang sukses,
bukan diparafrase ulang oleh model. Trace tool, authorization, temporal, dan
verification masuk ke `predictions.jsonl`, manifest, dan response API.

```bash
pokerag-generate --variant B6 --queries data/benchmark/tools/dev_tools.jsonl
pokerag-api --variant B6 --port 8000

# jalankan tool tanpa model, untuk audit
pokerag-tools document_version --doc-id bulba:0002363
pokerag-tools generation_check --entity Treecko --claimed-generation 3
```

Pada 15 query dev, B6 memilih tool 15/15, argumen 15/15, eksekusi 15/15,
temporal match 14/15, dan jawaban benar 14/15 secara inspeksi manual. B4 tanpa
tool hanya 8/15. Rincian dan batasannya di ADR-0023/0024 dan
`docs/experiments/B6-tools.md`.

Hasil prediksi bisa langsung dinilai:

```bash
pokerag-eval generation \
  --qrels data/benchmark/qrels/test.jsonl \
  --predictions artifacts/runs/B2-r00/predictions.jsonl
```

Model dipin ke `Qwen/Qwen2.5-1.5B-Instruct` revisi
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. Rinciannya di ADR-0016.

## API

UI memakai proxy Vite (`/api` → `127.0.0.1:8000`), jadi cukup jalankan dua
proses:

```bash
pokerag-api --port 8000
cd frontend && npm run dev
```

| Endpoint | Isi |
|---|---|
| `GET /api/health` | snapshot, `index_version`, strategi, generator, mode |
| `GET /api/search?q=&mode=&strategy=&k=&types=&generation=&doc_id=&heading=` | sitasi hasil retrieval; filter metadata opsional |
| `POST /api/chat` | `{message, settings}` → satu pesan asisten dengan sitasi; `settings.filter` opsional |

Settings UI dipetakan ke mode: dense+bm25 = `hybrid`, salah satu = `dense` atau
`bm25`, keduanya mati = `off` (tanpa retrieval, posisi B0).

Filter metadata B3 dikirim eksplisit, bukan ditebak dari teks query:

```bash
pokerag-retrieve --config configs/retrieval.serve.yaml search \
  "Which Fire-type from Generation I can learn Fly?" \
  --mode hybrid --filter-type fire --filter-generation 1
```

API menerima `types`, `generation`, `doc_id`, dan `heading`; chat menerima
`settings.filter` dengan bentuk yang sama. Query set untuk `pokerag-generate`
juga boleh membawa field `filter` per baris, dan runner meneruskannya ke
retrieval serta mencatatnya di manifest. UI menyediakan kontrol filter tipe dan
generasi; chat mengirimkannya sebagai `settings.filter`. Rincian dan batasannya
di ADR-0022.

Pada 14 query dev ber-filter, B3 hybrid/fixed + reranker menghasilkan MRR@5
0,929 dan nDCG@5 0,947; filter on/off memberi ranking yang sama dengan
`filter_compliance = 1,000` dan `empty_rate = 0,000`. Tabel lengkap dan
sensitivity `heading` ada di `docs/experiments/B3-metadata-filter.md`.

Untuk demo, API menjalankan B4 dengan Qwen **fp16**, sama seperti eksperimen.
bge-m3 untuk query berjalan di CPU, reranker di GPU, sehingga total VRAM sekitar
4,4 GB:

```bash
pokerag-api --variant B4 --port 8000
# tanpa GPU:
pokerag-api --no-generator
# opsi hemat memori, kualitas entitas menurun:
pokerag-api --variant B4 --load-in-4bit
```

Sejak WP-OBS-03, `--variant B0` sampai `B4` dan `B6` menjalankan
`VariantEngine`, sehingga varian bisa diganti per request lewat `/api/chat` dan
`/api/health` melaporkan `selectable_variants`. `--variant B5` tetap pinned
dengan adapter pilot SFT v1. Untuk kembali menyajikan tepat satu varian tanpa
engine dinamis (termasuk B6), tambahkan `--pinned`:

```bash
pokerag-api --variant B6 --pinned --port 8000
```

Retrieval di-warmup saat startup supaya chat pertama tidak menunggu pemuatan
embedder. UI memanggil `/api/chat`; jika API mati, store kembali ke mock dan
menulis peringatan di konsol. Proxy Vite bisa diarahkan lewat
`VITE_API_TARGET` (default `http://127.0.0.1:8000`).

Catatan: 4-bit pernah dicoba dan membuat model menukar Charmander dengan
Bulbasaur. Karena itu fp16 menjadi default; rinciannya di ADR-0019.

## Docker Compose — Qdrant Server

Tiga service: Qdrant Server, backend GPU, dan frontend Nginx. Panduan lengkap di
`docs/deployment.md`.

```bash
cp .env.example .env
docker compose build
docker compose up -d qdrant
docker compose run --rm backend python scripts/migrate_qdrant.py \
  --config configs/index.serve.yaml --url http://qdrant:6333 --force-staging
docker compose run --rm backend python scripts/check_qdrant_parity.py \
  --config configs/index.serve.yaml --url http://qdrant:6333
docker compose up -d
```

Frontend `http://127.0.0.1:8090`, API `http://127.0.0.1:8000`. Backend saja:
`docker compose up -d backend`. Override CPU:
`docker compose -f compose.yaml -f compose.cpu.yaml up -d backend`.

Default Compose memakai Qdrant Server dengan exact dense search
(`configs/retrieval.qdrant.yaml`). ANN hanya dipilih eksplisit lewat
`dense_search.exact: false`. Fallback embedded:
`POKERAG_CONFIG=configs/retrieval.serve.yaml docker compose up -d --force-recreate backend`.

Jupyter tetap native:

```bash
uv sync --extra notebook --extra gpu
uv run jupyter lab
```

## UI demo — chat, sitasi, setelan

`frontend/` berisi antarmuka React (Vite + TypeScript) bergaya panel GBA/Pokédex.
UI tersambung ke API; data mock hanya fallback saat API mati.

```bash
cd frontend
npm install
npm run dev      # http://localhost:5173
npm run build    # tsc --noEmit && vite build
```

| Bagian | Yang sudah ada |
|---|---|
| Chat | bubble pertanyaan/jawaban, indikator mengetik, saran pertanyaan saat kosong |
| Varian | badge varian aktif dari `/api/health` (B3/B6/STUB) |
| Sitasi | badge angka, kartu sumber dengan nomor dex + tipe, skor, panel entri lengkap + tautan Bulbapedia |
| B3 | filter tipe Pokémon, mode ANY/ALL, generasi I–III, reset |
| B6 | badge tool, status temporal, status verifikasi, detail tool trace |
| Setelan | toggle dense/BM25, strategi chunk, jumlah sumber |
| Riwayat | daftar percakapan, pilih, hapus, chat baru; disimpan di `localStorage` |
| Responsif | sidebar riwayat menjadi drawer di layar kecil |

Mock ada di `frontend/src/mock/data.ts`; satu jawaban menyertakan tool trace B6
untuk demo. Kontrak API ada di `frontend/README.md`.

Untuk demo B3/B6, jalankan satu API per varian:

```bash
pokerag-api --variant B3 --load-in-4bit --reranker-device cpu
pokerag-api --variant B6 --load-in-4bit --reranker-device cpu
```

Badge di UI mengikuti varian API yang sedang berjalan; ganti varian berarti
restart API lalu reload halaman.

## Etika dan lisensi data

Teks Bulbapedia berlisensi **CC BY-NC-SA 2.5**. Konsekuensinya dikodekan, bukan
hanya ditulis:

* `allow_redistribute = false` → teks korpus masuk `.gitignore`, tidak pernah di-commit.
* `allow_ft_training = false` → gate B5 nanti harus memakai dataset berlisensi lain.
* Setiap dokumen menyimpan URL, `revid`, timestamp, `sha1` dari API, `sha256` teks bersih, dan atribusi.
* Crawler mematuhi `Crawl-delay: 5` dan berhenti (bukan mengakali) kalau mendapat HTTP 403.

Rincian: `docs/legal/data-license.md`.

## Struktur

```
configs/corpus.v1.yaml     seleksi v1 (320 dokumen) - arsip
configs/corpus.v2.yaml     seleksi v2 (386 dokumen, Gen I-III)
configs/chunking.v*.yaml   tiga strategi, tokenizer model, budget token
configs/index.*.yaml       embedder, database, BM25
configs/retrieval.v1.yaml  index yang dibaca, kandidat, RRF, bobot
src/pokerag/core/          hashing, JSONL, logging
src/pokerag/ingest/        select, fetch, clean, dedup, validate, freeze, cli
src/pokerag/chunking/      fixed, heading, hierarchical, tokenizer, cli
src/pokerag/index/         build, embedding cache, Qdrant, BM25, identitas, cli
src/pokerag/retrieval/     dense, BM25, RRF, filter metadata, guard, pipeline, evaluasi, cli
src/pokerag/llm/           Qwen, planner, verifier, agent tool B6, prompt
src/pokerag/tools/         katalog dokumen, tool read-only, registry, authorization, cli
frontend/                  UI React (Vite): chat, sitasi, setelan, riwayat; fallback mock
data/benchmark/qrels/      qrels dev dan dev_filter (dinilai di level dokumen)
data/benchmark/tools/      query dev untuk evaluasi tool B6
tests/unit/                offset, dedup, politeness, seleksi, lisensi, index, retrieval, tools
artifacts/corpus/<name>/   artefak (diabaikan git), hanya manifest yang di-commit
docs/adr/                  keputusan teknis
docs/experiments/          tabel A1, B1, B3, dan B6 (di-commit)
docs/models/               identitas embedder (di-commit, hasil build)
```

## Keputusan yang masih terbuka

* Persetujuan dosen untuk dataset fakta turunan B5 v2 masih pending.
* Base generator B0–B5 (3B vs 1.5B) — memengaruhi seluruh rangkaian eksperimen.
