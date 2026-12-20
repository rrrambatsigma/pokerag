# PokéRAG — Frontend

Antarmuka chat bergaya panel GBA/Pokédex. UI tersambung ke API retrieval dan
tidak lagi memakai mock secara diam-diam: kegagalan backend ditampilkan sebagai
pesan error.

## Menjalankan

```bash
cd frontend
npm install
npm run dev
```

Buka `http://localhost:5173`.

Build produksi:

```bash
npm run build      # tsc --noEmit && vite build
npm run preview
```

## Yang sudah jalan

- Chat dan sitasi dari API. Backend mati memunculkan banner dan bubble error, bukan jawaban mock.
- Badge varian aktif dari `/api/health` (`B3`, `B6`, `STUB`).
- Panel sumber: klik badge sitasi atau kartu sumber untuk membuka entri lengkap
  beserta tautan ke Bulbapedia.
- Riwayat percakapan (daftar, pilih, hapus, chat baru), disimpan di
  `localStorage` (`pokerag.ui.v1`).
- Setelan: toggle dense/BM25, strategi chunking, jumlah sumber.
- **B3:** filter metadata tipe Pokémon dan generasi; filter dikirim sebagai
  `settings.filter`.
- **B6:** badge tool (`document_version`, `generation_check`), status temporal
  (`MATCH`/`MISMATCH`/`UNVERIFIED`), status verifikasi, dan detail tool trace.
- Setelan yang dipakai disimpan pada tiap jawaban asisten.
- Responsif: sidebar riwayat menjadi drawer di layar kecil.

## Error backend

Jika `/api/health` atau `/api/chat` gagal, `useChatStore` mengisi pesan asisten
dengan teks error eksplisit dan `error: true`. `App` juga menampilkan banner
"Backend tidak terhubung". `src/mock/data.ts` hanya menyimpan data statis
(snapshot, saran, riwayat contoh), bukan jawaban pengganti.

Produksi dilayani Nginx (`docker/nginx.conf`): aset statis dari `dist/`, dan
`/api/` diteruskan ke `http://backend:8000`.

Kontrak API yang dipakai:

```
GET /api/health -> { variant, tools, temporal, filter, ... }

POST /api/chat
{ "message": "...", "settings": { ..., "filter": { "types": ["fire"], "generation": 1 } } }

200 { "message": { text, citations, toolCalls, authorization, temporal, verification, ... } }
```

## Struktur

```
src/
  App.tsx                 layout, tab, modal
  components/             panel, chat, sitasi, setelan, komposer, primitives
  hooks/useChatStore.ts   state percakapan, health, localStorage, panggilan API
  lib/                    mode, format tanggal, penyimpanan, helper percakapan
  mock/data.ts            snapshot, sitasi contoh, seed riwayat
  styles.css              token warna, panel pixel, responsif
```

## Catatan

- Tidak ada sprite, logo, atau aset gambar Pokémon. Aksen dibuat dari tipe,
  nomor dex, dan gaya panel.
- Teks korpus berlisensi CC BY-NC-SA 2.5; atribusi ditampilkan di sidebar dan
  panel sumber.
