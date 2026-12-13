# ADR-0024 — B5 adapter aktif hanya untuk generator dan repair

**Status:** diterima
**Tanggal:** 2026-12-12

## Konteks

Spesifikasi dosen meminta LoRA/QLoRA dipasang pada base generator yang sama.
A4 membandingkan B4 tanpa adapter dengan B5 yang memakai adapter. Di
`runner.py`, generator yang memuat adapter juga diberikan kepada
`QwenVerifier`, sehingga B4 versus B5 mengubah generator sekaligus verifier.
Itu bukan perbandingan generator-only.

## Keputusan

1. **Adapter hanya aktif saat generator utama dan repair.** `QwenGenerator`
   memakai adapter secara default.
2. **Verifier selalu memakai base tanpa adapter.** `QwenVerifier` memanggil
   `complete(..., use_adapter=False)`.
3. **Satu base model, scope adapter yang aman.** `AdapterGate` memakai
   `RLock`; PEFT `disable_adapter()` dipakai di dalam lock dan selalu
   mengembalikan state setelah sukses atau exception.
4. **API demo belum mengekspos B5.** `VariantEngine` tetap B0–B4. Tidak ada
   jalur API yang memuat adapter, jadi tidak ada state switching di request
   API. Kalau B5 ditambahkan nanti, API wajib memakai `AdapterGate` yang sama.
5. **Tidak ada model kedua.** Scope adapter dipilih agar tetap muat di VRAM.

## Konsekuensi

- B5 generation dan repair memakai adapter; verifikasi memakai base B4.
- Request dengan adapter diserialisasi oleh lock selama scope adapter. Ini
  menghindari balapan state pada model bersama.
- Manifest run B5 mencatat path dan hash adapter.
- Test membuktikan gate menonaktifkan dan mengembalikan adapter, dan verifier
  memanggil model dengan `use_adapter=False`.

## Alternatif yang ditolak

- **Dua model penuh.** Tidak muat di 6 GB.
- **Verifier ikut adapter.** Mengubah dua komponen sekaligus dan melanggar A4.
- **Mengandalkan PEFT tanpa lock.** State adapter pada model bersama tidak aman
  untuk request bersamaan.
