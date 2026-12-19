> Notebook di folder ini memakai dataset **pilot SFT v1** (`data/sft/`).
> Dataset baru ada di SFT v2 (`data/sft/v2/`) dan belum dilatih ulang.

# Notebooks dan persiapan eksperimen

Folder ini menyimpan alat bantu untuk menjalankan eksperimen B0–B5. Tidak ada
kode produksi di sini.

## `b5_train_colab.ipynb` — T1

Notebook QLoRA untuk satu seed. Jalankan di Colab dengan Runtime → T4 GPU.
Isi notebook:

1. cek GPU dan torch,
2. clone branch `dev`,
3. install `peft`, `accelerate`, `bitsandbytes` (tanpa menimpa torch bawaan),
4. cek gate dataset `data/sft/manifest.json`,
5. `pokerag-sft train --seed 7`,
6. validasi `training.json` dan ukuran bobot,
7. zip adapter untuk diunduh.

Kriteria lolos ada di sel terakhir: `adapter_model.safetensors` ada,
`history` 3 epoch, `val_loss` menurun, `trainable_ratio` sekitar 1–2%, dan
`base_revision` tetap `989aa798…`.

Setelah diunduh, letakkan hasilnya di:

```
artifacts/adapters/B5-r7/
artifacts/adapters/B5-r17/
artifacts/adapters/B5-r27/
```

lalu periksa dari repo:

```bash
python scripts/check_adapter.py --path artifacts/adapters/B5-r7 --expect-seed 7
```

## `b0_b4_colab.ipynb` — T3

15 run B0–B4 × seed 7/17/27. Sel per varian bisa diulang setelah Colab putus:
run yang sudah punya 100 prediksi otomatis dilewati. Hasil ditulis ke
`/content/drive/MyDrive/pokerag/runs`.

Notebook ini juga memanggil dua script:

- `scripts/prepare_snapshot.py` — memindahkan hasil `fetch_artifacts.py` dari
  `artifacts/raw/` ke `artifacts/corpus/<snapshot>/`, lalu memverifikasi
  `chunks/*.parquet` dan `documents.parquet`.
- `scripts/collect_runs.py` — merangkum semua manifest run menjadi
  `runs-summary.csv` dan menandai run yang prediksinya tidak 100 atau dibuat
  dari working tree kotor.

### Kebersihan working tree

`tee` menulis `run-*.log` ke folder repo, sehingga `git status` menjadi kotor
dan manifest mencatat `code_dirty: true`. Notebook menambahkan pola itu ke
`.git/info/exclude` (hanya berlaku di sesi Colab, repo tidak berubah), jadi
run berikutnya mencatat `code_dirty: false`. Kalau sel itu terlewat, hapus
`run-*.log` sebelum menjalankan varian berikutnya.

### Memindahkan hasil run ke laptop

Zip dari Colab berisi prefix `runs/`, jadi **ekstrak di `artifacts/`**, bukan di
`artifacts/runs/`:

```
artifacts/runs/B0-r00/...
```

Kalau diekstrak di `artifacts/runs/`, hasilnya menjadi
`artifacts/runs/runs/B0-r00` dan `collect_runs.py` tidak menemukannya.

## Sumber query set — `data/tmp/queries.jsonl`

Query set eksperimen diturunkan dari pool anotator yang dibekukan:

| Item | Nilai |
|---|---|
| URL | `https://pokerag-annotator.prayudahlah.dev/data/pool.json` |
| `pool_sha256` | `d8ae071a36de1fa64804b64f5a084707deaf4f79a8c08e3ed7875c25c246a22e` |
| Query / passage | 100 / 2040 |
| ID query | `q0001`–`q0100` |
| Field yang dibutuhkan runner | `query_id`, `text`, `slice` |

`pool.json` tidak menyimpan `slice`, jadi metrik per slice (A6) baru bisa
dihitung setelah `queries.csv` dari repo anotator tersedia.

Buat ulang kapan saja:

```bash
python scripts/export_queries.py
```

Skrip memverifikasi jumlah query, ID unik, teks tidak kosong, jumlah passage,
dan mencocokkan `pool_sha256`.

## Catatan

- `data/tmp/` dan `artifacts/` di-gitignore: jangan commit query set, qrels,
  atau adapter.
- Notebook tidak menyentuh `data/benchmark/`, jadi tidak ada risiko kebocoran
  test ke training.
- Kalau `pip install` gagal di Colab, cukup pasang paket tambahan:
  `pip install -q peft accelerate bitsandbytes`.

## Research and diagnostics

`research/01_*.ipynb` through `08_*.ipynb` are permanent formal experiment notebooks.
`diagnostics/refXX/` contains temporary development-only notebooks. Preserve execution artifacts and summarize decisions in docs before archiving diagnostics. Do not tune on locked test. Diagnostics default to load mode.
