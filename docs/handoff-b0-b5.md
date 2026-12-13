> Status dataset: seluruh training adapter di dokumen ini adalah **pilot SFT v1**
> (`data/sft/`, ADR-0020). Dataset pengganti ada di SFT v2 (`data/sft/v2/`,
> ADR-0028) dengan split entity-disjoint dan citation binding. Hasil eksperimen
> lama tetap disimpan sebagai catatan historis; jangan ditimpa.

# Handoff: eksperimen B0–B5, A3, A4

Status per 30 November 2026. Branch: `feat/b5-experiments`, dibuat dari `dev`
(`897d676` + 4 commit persiapan).

## Yang sudah selesai

| Item | Bukti |
| --- | --- |
| Query set 100 query | `data/tmp/queries.jsonl` (di-gitignore), `q0001`–`q0100`, `pool_sha256` `d8ae071a36de` |
| Adapter B5 seed 7/17/27 | `artifacts/adapters/B5-r7`, `-r17`, `-r27`; 3 epoch, r=16, alpha=32, val loss 0.00181 / 0.00090 / 0.00045 |
| Integrasi adapter | smoke 2 query lolos, `adapter_sha256` terisi, jawaban benar, `verified: true` |
| B0 dan B1 × 3 seed | 6 run, 100 prediksi, 0 error — tetapi `code_dirty: true` (lihat catatan) |
| Notebook | `notebooks/b5_train_colab.ipynb`, `notebooks/b0_b4_colab.ipynb` (sel B0–B4, B5, A3, spot-check) |
| Script | `scripts/export_queries.py`, `check_adapter.py`, `prepare_snapshot.py`, `collect_runs.py` |

## Yang belum selesai

1. **B2, B3, B4** — belum ada run (B2 gagal CUDA OOM di Colab).
2. **B5 × 3 seed** — belum dijalankan (baru smoke 2 query).
3. **A3** (B4 tanpa verifier × 3 seed) — belum.
4. **Penilaian** — menunggu `data/benchmark/qrels/test.jsonl` dan `judgments.jsonl`.

## Blocker utama: CUDA OOM di B2

Gejala: `torch.OutOfMemoryError`, `this process has 14.52 GiB in memory use`,
GPU 15,6 GB. Artinya proses itu sendiri memakan hampir seluruh VRAM, bukan
proses lain.

Diagnosa yang harus dijalankan di sesi baru:

```bash
!python -c "import transformers, torch; print('transformers', transformers.__version__, 'torch', torch.__version__)"
!nvidia-smi
!pokerag-generate --variant B2 --queries data/tmp/queries.jsonl --run-index 0 --limit 1
```

- Kalau `--limit 1` juga OOM: model kemungkinan dimuat fp32, bukan fp16.
  Periksa `QwenGenerator` di `src/pokerag/llm/qwen.py` (`dtype=`) dan versi
  `transformers`; fp16 seharusnya ±3 GB untuk Qwen 1.5B.
- Kalau `--limit 1` lolos tetapi 100 query gagal: memori menumpuk antar query.
  Uji `--limit 5`, `--limit 20` untuk menemukan titik gagalnya.

`run_variant` menulis prediksi di akhir, jadi run yang OOM tidak tersimpan dan
harus diulang dari awal.

## Berkas yang dibagikan lewat Drive (bukan git)

| File | Ukuran | Isi |
| --- | --- | --- |
| `adapters-3seed.zip` | 195 MB | `B5-r7`, `B5-r17`, `B5-r27` |
| `queries.jsonl` | 9 KB | 100 query test |
| `runs-b0b1.zip` | <1 MB | run B0/B1 (opsional, untuk pembanding) |

Jangan commit `artifacts/` (di-gitignore) atau adapter ke git.

## Setup di mesin baru / Colab

```bash
git clone -b feat/b5-experiments https://github.com/rrrambatsigma/pokerag.git
cd pokerag
pip install -q -e ".[dev]" peft accelerate bitsandbytes

python scripts/fetch_artifacts.py --extract
python scripts/prepare_snapshot.py        # unduh -> layout snapshot
python scripts/export_queries.py          # atau upload queries.jsonl

unzip -q adapters-3seed.zip -d artifacts/adapters
python scripts/check_adapter.py --path artifacts/adapters/B5-r7  --expect-seed 7
python scripts/check_adapter.py --path artifacts/adapters/B5-r17 --expect-seed 17
python scripts/check_adapter.py --path artifacts/adapters/B5-r27 --expect-seed 27
```

`prepare_snapshot.py` aman diulang; file yang sudah ada tidak ditimpa.

## Urutan kerja yang tersisa

Isi `queries.jsonl` dulu (upload ke `data/tmp/`), lalu:

```bash
# B2 - B4 (lewati yang sudah ada)
for v in B2 B3 B4; do
  for i in 0 1 2; do
    pokerag-generate --variant $v --queries data/tmp/queries.jsonl \
      --run-index $i --out-root /content/drive/MyDrive/pokerag/runs
  done
done

# B5 x 3 seed (adapter wajib ada untuk ketiga seed)
for i in 0 1 2; do
  pokerag-generate --variant B5 --queries data/tmp/queries.jsonl \
    --run-index $i --out-root /content/drive/MyDrive/pokerag/runs
done

# A3: B4 tanpa verifier, folder terpisah supaya B4-r00 tidak tertimpa
for i in 0 1 2; do
  pokerag-generate --variant B4 --no-verifier --queries data/tmp/queries.jsonl \
    --run-index $i --out-root /content/drive/MyDrive/pokerag/runs/A3-noverifier
done
```

Ringkas hasil:

```bash
python scripts/collect_runs.py \
  --runs artifacts/runs artifacts/runs/A3-noverifier \
  --label runs A3-noverifier
```

## Batasan yang harus ditulis di laporan

1. `sufficiency` dan retrieval retry **belum dipakai** `runner.py`; B4 secara
   efektif = planner + verifier + bounded repair. A3 hanya menguji verifier.
2. B6 tidak dijalankan; implementasi tool belum ada.
3. 3 seed hanya variasi sampling, bukan 3 run independen dengan index dibangun
   ulang seperti bunyi rubrik repeatability.
4. Tanpa GPU, satu jawaban B5 di CPU ±11,5 menit (p50 690 detik).
5. `code_dirty: true` pada run B0/B1 berasal dari `run-*.log` di folder repo,
   bukan perubahan kode. Notebook terbaru mengecualikannya lewat
   `.git/info/exclude`.

## Catatan teknis lain

- Qdrant mode lokal hanya boleh satu klien per folder dalam satu proses;
  jangan membuka dua strategi sekaligus.
- `pokerag-eval score` membaca qrels format lama (`dev.jsonl`), sedangkan
  `pokerag-eval build` menghasilkan format baru. Ekspor anotator memakai field
  `relevance_level`, sementara `src/pokerag/eval/qrels.py` membaca `relevance`
  — perlu patch sebelum membangun `test.jsonl`.
- Cohen's kappa belum ada kodenya; agreement harus dihitung terpisah.
