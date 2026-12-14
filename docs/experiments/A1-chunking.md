# A1 — audit chunking (tanpa retrieval)

> Dibuat otomatis oleh `pokerag-chunk report`; tidak ada chunk yang dibangun
> ulang dan tidak ada vektor yang disentuh. Angka berasal dari
> `chunks/<strategi>.parquet` dan `documents.parquet` pada snapshot ini.

- snapshot: `pokerag-corpus-v2` — `5eda7c8efc03f6fe`
- tokenizer: `hf:BAAI/bge-m3`, budget 1024 token, `min_chars_keep` 80 karakter

## Ukuran dan biaya

| Strategi | Unit | Parent | char p50 / p95 / max | token p50 / p95 / max | total token | dibuang | < min | cakupan |
|---|---|---|---|---|---|---|---|---|
| `fixed` | 11642 | 0 | 2048 / 2048 / 2048 | 598 / 784 / 1005 | 7,116,665 | 0 | 0 | 100.0% |
| `heading` | 27902 | 0 | 1108 / 1200 / 1200 | 302 / 448 / 627 | 6,912,384 | 607 | 795 | 99.8% |
| `hierarchical` | 28786 | 15803 | 600 / 1000 / 1000 | 241 / 365 / 512 | 6,643,517 | 1542 | 1048 | 99.9% |

## Integritas batas potongan

| Strategi | mulai bersih | berhenti bersih | mulai di heading | mulai di tengah kata | berhenti di tengah kata | memotong batas h2 | mirip tabel |
|---|---|---|---|---|---|---|---|
| `fixed` | 6.8% | 3.3% | 3.4% | 57.5% | 55.9% | 2539 | 6.9% |
| `heading` | 38.7% | 26.8% | 36.4% | 36.6% | 35.4% | 0 | 7.7% |
| `hierarchical` | 16.0% | 11.2% | 13.2% | 51.1% | 50.8% | 0 | 8.1% |

## Fragmentasi section

| Strategi | section | utuh dalam 1 chunk | pecah ≥3 chunk | p50 | p95 | maks | tidak tersentuh |
|---|---|---|---|---|---|---|---|
| `fixed` | 15262 | 53.8% | 15.7% | 1 | 5 | 34 | 0 |
| `heading` | 15262 | 41.0% | 28.5% | 2 | 7 | 55 | 607 |
| `hierarchical` | 15262 | 49.6% | 24.6% | 1 | 10 | 77 | 607 |

## Redundansi overlap

| Strategi | karakter chunk | karakter unik | duplikat | redundansi | token duplikat (≈) |
|---|---|---|---|---|---|
| `fixed` | 23,491,196 | 20,609,660 | 2,881,536 | 12.3% | 720,384 |
| `heading` | 22,775,478 | 20,569,948 | 2,205,530 | 9.7% | 551,382 |
| `hierarchical` | 21,884,766 | 20,579,425 | 1,305,341 | 6.0% | 326,335 |

## Distribusi ukuran (token, unit saja)

| Strategi | <200 | 200-400 | 400-600 | 600-800 | 800-1024 | >1024 |
|---|---|---|---|---|---|---|
| `fixed` | 105 | 117 | 5707 | 5240 | 473 | 0 |
| `heading` | 11128 | 14315 | 2458 | 1 | 0 | 0 |
| `hierarchical` | 12517 | 15484 | 785 | 0 | 0 | 0 |

## Struktur parent/child (`hierarchical`)

- parent: 15,803 (tidak di-embed), child: 28,786
- child per parent: p50 2, p95 2, maks 2
- parent tanpa child: 0
- token di parent: 6,237,795 (tidak masuk index)
- pelanggaran invariant child ⊂ parent: **0**

## Definisi

| Metrik | Definisi |
|---|---|
| Unit | chunk yang di-embed (`role != parent`) |
| Parent | baris `hierarchical` untuk context expansion, tidak di-embed |
| mulai bersih | chunk mulai di `char_start` sebuah section, atau karakter non-spasi sebelumnya adalah `.` `!` `?` `:` `;` atau tanda kutip/penutup |
| berhenti bersih | karakter non-spasi sebelum `char_end` adalah akhir kalimat, atau chunk berakhir di akhir dokumen |
| mulai tepat di heading | `char_start` sama dengan `char_start` sebuah section |
| tengah kata | karakter sebelum dan sesudah batas keduanya huruf/angka |
| memotong batas h2 | ada section level 2 yang mulai di dalam rentang chunk |
| mirip tabel | lebih dari 30% karakter chunk bukan huruf/spasi |
| fragmentasi section | jumlah chunk yang beririsan dengan satu section |
| utuh dalam 1 chunk | section hanya disentuh satu chunk — syarat satu chunk bisa dikutip untuk satu fakta |
| redundansi overlap | (jumlah karakter chunk − gabungan span) / jumlah karakter chunk |
| token duplikat | perkiraan dari redundansi karakter (÷4), bukan hitungan tokenizer |
| cakupan | proporsi teks dokumen yang tercakup minimal satu chunk |

## Ancaman validitas

* Deteksi batas kalimat berbasis karakter, bukan parser kalimat; singkatan
  seperti "vs." dapat dihitung sebagai akhir kalimat.
* `mirip tabel` adalah proksi; tabel dengan banyak kata tetap terhitung
  sebagai prosa.
* Token duplikat adalah perkiraan; laporan retrieval nanti memakai token
  nyata dari konteks top-k.
* Section kecil (mis. heading kosong) tetap dihitung; jumlah section tidak
  sama dengan jumlah fakta.

## Reproduksi

```bash
pokerag-chunk build
pokerag-chunk report
```
