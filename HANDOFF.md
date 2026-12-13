# HANDOFF — eksperimen B0–B5, A3, A4

Ringkasan untuk melanjutkan pekerjaan. Versi lengkap: `docs/handoff-b0-b5.md`.

- **Branch:** `feat/b5-experiments` (dibuat dari `dev` @ `897d676`, `dev` tidak disentuh)
- **Status:** persiapan selesai; B2–B4, B5 × 3, dan A3 belum dijalankan
- **Blocker:** CUDA OOM saat menjalankan B2 di Colab

## A. Yang sudah selesai (jangan diulang)

1. **Query set 100 test** — `q0001`–`q0100`, `pool_sha256` `d8ae071a36de`.
   Dibagikan lewat Drive sebagai `queries.jsonl` (jangan commit; `data/tmp/` di-gitignore).
2. **Adapter B5 3 seed** — `B5-r7`, `B5-r17`, `B5-r27`; 3 epoch, LoRA r=16/alpha=32,
   val loss 0.00181 / 0.00090 / 0.00045. Dibagikan sebagai `adapters-3seed.zip` (195 MB).
3. **Integrasi adapter terbukti** — smoke 2 query: `adapter_sha256` terisi, jawaban
   benar, `verified: true`.
4. **B0 dan B1 × 3 seed** — 6 run, 100 prediksi, 0 error. Ada di `runs-b0b1.zip`.
5. **Perkakas** — notebook `b0_b4_colab.ipynb` (B0–B4, B5, A3, spot-check) dan
   `b5_train_colab.ipynb`; script `export_queries`, `check_adapter`,
   `prepare_snapshot`, `collect_runs`.

## B. Yang harus dikerjakan

Urut, jangan dilompati.

### 1. Setup

```bash
git clone -b feat/b5-experiments https://github.com/rrrambatsigma/pokerag.git
cd pokerag
pip install -q -e ".[dev]" peft accelerate bitsandbytes
python scripts/fetch_artifacts.py --extract
python scripts/prepare_snapshot.py
```

### 2. Taruh input

- `queries.jsonl` → `data/tmp/queries.jsonl`
- `unzip -q adapters-3seed.zip -d artifacts/adapters`

### 3. Cek adapter (harus `ok` ketiganya)

```bash
python scripts/check_adapter.py --path artifacts/adapters/B5-r7  --expect-seed 7
python scripts/check_adapter.py --path artifacts/adapters/B5-r17 --expect-seed 17
python scripts/check_adapter.py --path artifacts/adapters/B5-r27 --expect-seed 27
```

### 4. Selesaikan OOM dulu

```bash
!nvidia-smi
!pokerag-generate --variant B2 --queries data/tmp/queries.jsonl --run-index 0 --limit 1
```

- `--limit 1` juga OOM → model kemungkinan dimuat fp32, bukan fp16. Jangan lanjut.
- `--limit 1` lolos tetapi 100 query gagal → memori menumpuk antar query; uji
  `--limit 5` dan `--limit 20` untuk menemukan titik gagalnya.

`run_variant` menulis prediksi di akhir, jadi run yang OOM harus diulang.

### 5. Jalankan sisa eksperimen

```bash
for v in B2 B3 B4; do for i in 0 1 2; do
  pokerag-generate --variant $v --queries data/tmp/queries.jsonl --run-index $i \
    --out-root /content/drive/MyDrive/pokerag/runs
done; done

for i in 0 1 2; do
  pokerag-generate --variant B5 --queries data/tmp/queries.jsonl --run-index $i \
    --out-root /content/drive/MyDrive/pokerag/runs
done

for i in 0 1 2; do
  pokerag-generate --variant B4 --no-verifier --queries data/tmp/queries.jsonl --run-index $i \
    --out-root /content/drive/MyDrive/pokerag/runs/A3-noverifier
done
```

### 6. Ringkas dan kirim balik

```bash
python scripts/collect_runs.py --runs artifacts/runs artifacts/runs/A3-noverifier \
  --label runs A3-noverifier
```

Zip folder `runs` dan kirim. Target: 21 baris, tiap run 100 prediksi,
`code_dirty: false`.

## C. Aturan aman

- Jangan commit `artifacts/`, `data/tmp/`, adapter, atau qrels.
- Jangan push ke `dev`; kerja di branch sendiri.
- Jangan memakai query test untuk training.
- Jangan menimpa run: A3 wajib `--out-root .../A3-noverifier`.
- Satu notebook per GPU; dua notebook aktif bersamaan menghasilkan OOM palsu.
- Jangan menghapus `B0-r0*`/`B1-r0*` sebelum hasil pengganti ada.
- Kalau Colab putus, ulangi sel variannya; run yang sudah 100 prediksi dilewati.

## D. Yang masih menunggu (bukan tugas runner)

- `data/benchmark/qrels/test.jsonl` dan `judgments.jsonl` untuk penilaian A3/A4.
- Patch pembacaan `relevance_level` di `src/pokerag/eval/qrels.py`.
- Cohen's kappa untuk agreement anotator.

## E. Pembagian akhir

| Siapa | Kerjaan |
| --- | --- |
| Teman | Run B2–B4 (kalau belum ada), B5 × 3, A3 × 3, kirim zip `runs` |
| Kamu | Validasi hasil, qrels + judgments, tabel metrik, laporan |
