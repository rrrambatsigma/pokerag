# ADR-0029 — Docker Compose, Qdrant Server, dan lingkungan notebook native

**Status:** diterima
**Tanggal:** 2026-12-13

## Konteks

Selama eksperimen, Qdrant berjalan embedded di dalam proses Python dengan
database on-disk di `artifacts/indexes/qdrant`. Model, corpus, index, dan adapter
semuanya ada di host. Cara ini cukup untuk satu proses, tetapi menyulitkan demo
yang menjalankan frontend, backend, dan tool sekaligus: database embedded hanya
bisa dibuka satu proses, dan backend harus selalu berada di mesin yang sama
dengan berkas index.

Kebutuhan yang disetujui:

- satu perintah untuk menyalakan frontend, backend, dan vector database,
- backend memakai GPU NVIDIA,
- frontend produksi dilayani Nginx dengan proxy API,
- `docker compose up -d backend` cukup untuk backend beserta dependensinya,
- Jupyter tetap native di host,
- corpus, index, adapter, cache model, dan artefak eksperimen tetap persisten,
- migrasi koleksi Qdrant yang sudah ada tanpa embedding ulang,
- Qdrant embedded tetap tersedia sebagai fallback,
- parity retrieval divalidasi sebelum server menjadi default.

## Keputusan

1. **Tiga service Compose** di `compose.yaml`: `qdrant` (`qdrant/qdrant:v1.20.3`),
   `backend` (`docker/backend.Dockerfile`), dan `frontend`
   (`docker/frontend.Dockerfile` + Nginx). Port hanya di-bind ke `127.0.0.1`.
2. **Backend memakai Python 3.11 slim dan `uv sync --frozen --extra gpu`**, jadi
   versi PyTorch dan dependensi lain sama dengan `uv.lock`. GPU diberikan lewat
   `gpus: all`; CPU override memakai `compose.cpu.yaml` dengan `gpus: !reset []`.
3. **Qdrant Server dengan exact dense search adalah konfigurasi kanonik.**
   Endpoint diatur di `configs/index.qdrant.yaml` (`http://127.0.0.1:6333`) dan
   dapat dioverride `POKERAG_QDRANT_URL` hanya untuk konfigurasi bermode server
   (Docker memakai `http://qdrant:6333`). Compose default memakai
   `configs/retrieval.qdrant.yaml` dengan `dense_search.exact: true`. ANN tetap
   tersedia dengan mengubah flag itu menjadi `false`, tetapi bukan default.
   Identitas embedder, snapshot, dan manifest tidak berubah.
4. **Migrasi tanpa embedding ulang** lewat `scripts/migrate_qdrant.py`. Sumber
   embedded disalin ke direktori staging sebelum dibuka, lalu id, payload, dan
   vektor disalin apa adanya. Koleksi target yang sudah ada hanya dilewati
   setelah validasi integritas penuh; tidak ada penghapusan otomatis.
5. **Parity adalah gate** lewat `scripts/check_qdrant_parity.py`: exact dense
   untuk tiga strategi, BM25, hybrid melalui pipeline, dan reranked top-5 pada
   query dev. Toleransi tidak dilonggarkan untuk melewati kegagalan.
6. **Jupyter tetap native** di host dengan extra `notebook`
   (JupyterLab, ipykernel, matplotlib, seaborn). Docker tidak menjalankan
   notebook.
7. **Frontend tidak lagi memakai mock secara diam-diam.** Kegagalan backend
   ditampilkan sebagai pesan error eksplisit dan banner koneksi.

## Konsekuensi

- Image backend besar karena wheel CUDA, dan build pertama butuh waktu.
- VRAM 6 GB cukup untuk B4 fp16 (sekitar 4,4 GB) tetapi tidak menyisakan banyak
  ruang; 4-bit tetap opsi dengan penurunan kualitas yang sudah dicatat di
  ADR-0019.
- Migrasi adalah langkah setup terpisah. Startup normal tidak pernah memigrasi,
  membangun index, atau melatih model.
- Menjalankan backend dan CLI native bersamaan pada database embedded akan
  berebut lock. Gunakan Qdrant Server untuk penggunaan bersamaan.
- Exact search menambah latensi dibanding ANN. Pada 30 query dev, p50 dense
  exact 13,0 ms (fixed), 18,0 ms (heading), dan 16,1 ms (hierarchical) di mesin
  pengujian. Angka ini diagnostik migrasi, bukan benchmark final.
- Exact dense bersifat kanonik karena embedded Qdrant melakukan brute force.
  Parity diuji pada 30 query dev untuk tiga strategi, dense, BM25, hybrid,
  reranked top-5, dan 14 query dev ber-filter. Hasil exact: seluruh daftar
  peringkat dan skor identik dalam toleransi 1e-6.
- ANN tidak dipakai sebagai default karena HNSW approximate menghasilkan
  perbedaan peringkat pada 2 dari 30 query (RRF hingga 6,1e-03). Laporan ANN
  lama disimpan terpisah sebagai `artifacts/reports/qdrant-parity-ann.json`.
- Toleransi skor dense tetap 1e-6. Reranker memakai toleransi terpisah yang
  diturunkan dari inferensi berulang pada kandidat dan urutan yang sama; pada
  pengujian ini variasi 0,0 sehingga toleransi tetap 1e-6. Peringkat dan id
  evidence wajib identik.
- Konfigurasi embedded dipertahankan sebagai fallback, dan override endpoint
  tidak boleh mengubah konfigurasi embedded menjadi server.

## Alternatif yang ditolak

- **Vector database tertanam di image.** Menyalin 670 MB ke setiap build dan
  memisahkan data dari artefak eksperimen.
- **Snapshot API untuk migrasi.** Format snapshot Qdrant local bukan format
  server, sehingga scroll + upsert lebih aman.
- **Menjalankan Jupyter di container.** Menambah service dan menyulitkan akses
  GPU serta berkas eksperimen.
- **Mock sebagai fallback default.** Menyembunyikan backend mati dan membuat
  angka demo terlihat seperti hasil sistem.
