# SFT v2

Dataset supervised untuk B5, dibangun dari fakta snapshot `pokerag-corpus-v2`.
v1 di `data/sft/` tetap utuh.

## Komposisi

| Item | Nilai |
|---|---:|
| Question items | 100 |
| Single-fact | 80, 20 per jenis |
| Multi-fact | 20, 5 per kategori |
| Contoh | 300 |
| Clean / hard / abstain | 100 / 100 / 100 |
| Train | 249 |
| Validation | 51 |
| Split | entity-disjoint dan distractor-disjoint |

Kategori multi-fact: `catch_compare`, `type_compare`, `egg_compare`,
`evolution_type`.

## Berkas

| Berkas | Isi |
|---|---|
| `items.jsonl` | 100 item, supporting evidence, template jawaban |
| `examples.jsonl` | 300 contoh final dengan evidence dan target |
| `train.jsonl` | chat-format train |
| `val.jsonl` | chat-format validation |
| `manifest.json` | hash, split, gate, status review dan lisensi |
| `validation.json` | hasil gate final |

Payload reviewer ada di `artifacts/sft/v2/reviewer.json` dan salinan
`pokerag-annotator/public/data/answers/sft-v2.json`. Keduanya gitignored.

## Review

- 50 item × 3 varian = 150 task.
- `target` berisi JSON lengkap: `answer`, `citations`, `abstain`.
- Reviewer memeriksa fakta, kecukupan evidence, distractor, sitasi, dan abstain.
- Ekspor reviewer dapat diterapkan dengan:

```bash
uv run pokerag-sft apply-review \
  --dataset data/sft/v2 \
  --reviewer artifacts/sft/v2/reviewer.json \
  --review exports/sft-review.jsonl \
  --out data/sft/v2-reviewed
```

Perintah ini memvalidasi task hash, mengganti target, dan menjalankan ulang gate.

## Batasan

- Gate mekanis tidak membuktikan faithfulness semantik; review manusia tetap
  diperlukan.
- Status persetujuan dosen untuk data fakta turunan belum final.
- Versi reviewed digunakan untuk adapter final B5/B6 pada seed 7, 17, dan 27. Payload dan adapter disimpan lokal.
- File JSONL tidak didistribusikan pada tree final sambil menunggu kejelasan izin distribusi. Manifest dan hasil validasi tetap tersedia.
