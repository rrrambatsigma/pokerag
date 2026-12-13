# Validasi 20 Complex Questions

Dibuat oleh `scripts/build_complex_benchmark.py`.
Manifest internal ada di `artifacts/complex/manifest.jsonl` dan tidak boleh dikirim ke anotator buta.

| Pemeriksaan | Hasil |
|---|---:|
| Query | 20 |
| Answerable | 17 |
| Unanswerable | 3 |
| Multi-document | 9 |
| Duplikat dengan core/dev/SFT/few-shot | 0 |
| Overlap entitas SFT | 0 |

## Daftar

| ID | Kategori | Answerability | Evidence | Multi-doc |
|---|---|---|---:|---|
| c0001 | comparison | answerable | 2 | True |
| c0002 | comparison | answerable | 2 | True |
| c0003 | comparison | answerable | 2 | True |
| c0004 | comparison | answerable | 2 | True |
| c0005 | sequential | answerable | 1 | False |
| c0006 | sequential | answerable | 1 | False |
| c0007 | sequential | answerable | 1 | False |
| c0008 | sequential | answerable | 1 | False |
| c0009 | constraints | answerable | 2 | True |
| c0010 | constraints | answerable | 3 | True |
| c0011 | constraints | answerable | 3 | True |
| c0012 | constraints | answerable | 2 | True |
| c0013 | temporal | answerable | 1 | False |
| c0014 | temporal | answerable | 1 | False |
| c0015 | temporal | answerable | 1 | False |
| c0016 | temporal | answerable | 1 | False |
| c0017 | unanswerability | unanswerable | 0 | False |
| c0018 | unanswerability | unanswerable | 0 | False |
| c0019 | unanswerability | answerable | 2 | True |
| c0020 | unanswerability | unanswerable | 0 | False |

Rincian expected answer dan evidence ada di manifest internal.

