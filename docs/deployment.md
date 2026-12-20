# Deployment: Docker Compose dengan Qdrant Server

Runbook untuk menjalankan PokeRAG sebagai tiga container: Qdrant Server,
backend GPU, dan frontend Nginx. Untuk eksperimen offline, cara native di
README tetap berlaku.

## Prasyarat

| Kebutuhan | Cek |
| --- | --- |
| Docker dan Compose | `docker --version`, `docker compose version` |
| Driver NVIDIA | `nvidia-smi` |
| NVIDIA Container Toolkit | `docker info --format '{{json .Runtimes}}'` harus memuat `nvidia` |
| GPU terlihat container | `docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi` |
| Artefak | `artifacts/corpus`, `artifacts/indexes`, `artifacts/adapters` |
| Cache model | `~/.cache/huggingface` berisi bge-m3, reranker, dan Qwen |

Kalau `nvidia` belum ada di daftar runtime:

```bash
sudo pacman -S --needed nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Di distro Debian/Ubuntu, gunakan paket `nvidia-container-toolkit` dari repo
NVIDIA dan perintah `nvidia-ctk` yang sama.

## Konfigurasi

```bash
cp .env.example .env
```

| Variabel | Arti |
| --- | --- |
| `POKERAG_VARIANT` | Varian API, default `B4` (fp16) |
| `POKERAG_API_PORT` | Port host API, default `8001` (port internal tetap `8000`) |
| `POKERAG_FRONTEND_PORT` | Port host frontend, default `8090` |
| `POKERAG_UID`, `POKERAG_GID` | UID/GID host agar `artifacts/` tidak jadi milik root |
| `HF_CACHE_DIR` | Path absolut cache Hugging Face di host |
| `HF_HUB_OFFLINE` | `1` untuk memaksa cache lokal |

`POKERAG_QDRANT_URL` sudah diisi `http://qdrant:6333` oleh Compose. Untuk CLI
native gunakan `configs/retrieval.qdrant.yaml` yang menunjuk
`http://127.0.0.1:6333`.

## Setup pertama

Artefak bisa diunduh dari host atau dari container. Dari host:

```bash
uv sync --extra gpu
uv run python -m pokerag.bootstrap
```

Build image:

```bash
docker compose build
```

Nyalakan Qdrant, lalu migrasi koleksi embedded. Migrasi menyalin database
sumber ke `artifacts/tmp/qdrant-migrate` sebelum dibuka, jadi database asli
tidak tersentuh.

```bash
docker compose up -d qdrant
docker compose run --rm backend python scripts/migrate_qdrant.py \
  --config configs/index.serve.yaml \
  --url http://qdrant:6333 \
  --force-staging
```

Validasi parity terhadap database embedded:

```bash
docker compose run --rm backend python scripts/check_qdrant_parity.py \
  --config configs/index.serve.yaml \
  --url http://qdrant:6333
```

Keduanya menulis laporan di `artifacts/reports/`. Migrasi baru dianggap selesai
setelah exact dense, BM25, dan hybrid lulus.

Nyalakan semuanya:

```bash
docker compose up -d
```

Frontend di `http://127.0.0.1:8090`, API di `http://127.0.0.1:8001`,
Qdrant di `http://127.0.0.1:6333`.

Default Compose memakai `configs/retrieval.qdrant.yaml` dengan exact dense
search terhadap Qdrant Server. ANN tetap bisa dipilih dengan mengubah
`dense_search.exact` menjadi `false` pada file itu; HNSW tidak diubah dan bukan
default.

CLI native memakai server yang sama:

```bash
uv run pokerag-retrieve --config configs/retrieval.qdrant.yaml check
```

Fallback embedded (Qdrant lokal di dalam container):

```bash
POKERAG_CONFIG=configs/retrieval.serve.yaml \
  docker compose up -d --force-recreate backend
```

Atau native:

```bash
uv run pokerag-api --config configs/retrieval.serve.yaml --variant B4
```

Jangan menjalankan backend server dan CLI embedded bersamaan; Qdrant local
mengunci direktori.

## Startup berikutnya

```bash
docker compose up -d            # frontend + backend + qdrant
docker compose up -d backend    # backend + qdrant saja
docker compose logs -f backend
```

Startup normal tidak pernah memigrasi, membangun index, atau melatih model.

## Varian B5 dan B6

Ganti varian lewat `.env`, lalu nyalakan ulang backend:

```bash
sed -i 's/^POKERAG_VARIANT=.*/POKERAG_VARIANT=B6/' .env
docker compose up -d backend
```

B5 membutuhkan `artifacts/adapters/B5-r7` dan selalu memakai mode pinned.
B6 membutuhkan tool catalog dan Qdrant Server yang berisi koleksi heading.
Dengan WP-OBS-03, B6 ikut `VariantEngine` dan bisa dipilih per request bersama
B0-B4. Untuk menyajikan B6 sebagai satu varian pinned seperti sebelumnya,
tambahkan `--pinned` ke command backend:

```bash
pokerag-api --variant B6 --pinned --host 0.0.0.0 --port 8000
```

Health membedakan `adapter_paths` (path yang dikonfigurasi), `adapters_available`
(path yang ada di disk), dan `adapters_loaded` (adapter yang dimuat proses ini).

## Override CPU

```bash
docker compose -f compose.yaml -f compose.cpu.yaml up -d backend
```

Override ini menghapus permintaan GPU (`gpus: !reset []`), mengosongkan
`CUDA_VISIBLE_DEVICES`, dan menjalankan API dengan `--device cpu
--reranker-device cpu`. Embedding tetap memakai config yang sama, jadi identitas
index tidak berubah. Model fp16 di CPU akan lambat; ini untuk validasi
fungsional, bukan pengukuran.

## Notebook native

```bash
# uv
uv sync --extra notebook --extra gpu
uv run jupyter lab

# venv standar
python3.11 -m venv .venv
. .venv/bin/activate
pip install -e ".[notebook,gpu]"
jupyter lab
```

Notebook tidak dijalankan di Docker. Sel yang memakai `google.colab` tetap
hanya berjalan di Colab; sel lain berjalan di Jupyter host.

## Troubleshooting

| Gejala | Penyebab dan tindakan |
| --- | --- |
| `could not select device driver` | Toolkit belum terdaftar; jalankan `nvidia-ctk runtime configure` lalu restart Docker |
| Healthcheck backend gagal | Model masih dimuat atau Qdrant belum siap; lihat `docker compose logs backend` |
| `Qdrant belum siap` | Container qdrant belum listen; cek `docker compose ps` dan port 6333 |
| `selisih vektor ... melebihi toleransi` | Target tidak identik; jangan hapus otomatis, periksa lalu migrasi ulang dengan `--recreate` hanya setelah aman |
| `id set tidak lengkap` | Migrasi terputus; jalankan ulang migrasi, bukan skip |
| Hybrid berbeda dari embedded | Pastikan `dense_search.exact: true`; ANN approximate hanya untuk eksperimen |
| Berkas artifacts milik root | Pastikan `POKERAG_UID`/`POKERAG_GID` sama dengan `id -u`/`id -g` |
| OOM GPU | Turunkan varian atau jalankan `--load-in-4bit`; kualitas turun (ADR-0019) |
