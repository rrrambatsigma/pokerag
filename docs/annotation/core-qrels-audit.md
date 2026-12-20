# Audit Core Qrels

Dibuat oleh `scripts/audit_core_qrels.py`. Artefak asli tidak diubah.

## Ringkasan

| Item | Nilai |
|---|---:|
| Baris qrels gabungan | 2157 |
| Baris asli adjudikasi | 2140 |
| Baris addendum kurator | 17 |
| Query summary | 100 |
| Duplikat (query, chunk) | 0 |
| Chunk hilang dari snapshot | 0 |
| Doc ID tidak cocok | 0 |
| Revid tidak cocok | 0 |
| Offset tidak cocok | 0 |
| Query text tidak cocok | 0 |
| Pool hash unik | 1 |
| Answerable / unanswerable | 85 / 15 |
| Level 0 / 1 / 2 | 1844 / 131 / 82 |

## Parser

`read_export` kini memprioritaskan `relevance_level`, lalu `relevance`.
Level 0 tidak masuk gold document, dan query summary menentukan
answerability. Sebelum perbaikan, semua baris ber-`doc_id` dianggap
relevan sehingga 1.844 passage level 0 bisa masuk gold.

## Answerability passage versus summary

Ada 12 query dengan flag passage yang tidak seragam atau bertentangan
dengan summary. Ini metadata lama, bukan bukti bahwa passage-nya salah.

| Query | Summary | Passage true | Passage false |
|---|---:|---:|---:|
| q0002 | True | 1 | 21 |
| q0011 | True | 2 | 21 |
| q0036 | True | 2 | 21 |
| q0044 | True | 1 | 24 |
| q0050 | True | 2 | 21 |
| q0057 | True | 0 | 23 |
| q0062 | True | 0 | 21 |
| q0074 | True | 1 | 22 |
| q0076 | True | 2 | 22 |
| q0085 | True | 0 | 24 |
| q0094 | True | 2 | 20 |
| q0099 | True | 0 | 22 |

Tindakan: `qrels-normalized.jsonl` menyalin answerability summary ke setiap
baris passage. Nilai asli disimpan di `answerable_original` bila berubah.
Baris yang berubah: 262.

## q0097

Summary answerable: `False`. Passage level 1:

- `d79b0b6f77095578` Aggron (Pokémon) level 1: Aggron and Garchomp (into Mega Garchomp Z) are the only dual-type Pokémon that become single-type upon Mega Evolving. | Mega Aggron is tied with Mega Steelix for the highest base Defense stat among all Steel-type Pokémon

Passage ini menyebut Garchomp hanya sebagai pembanding, bukan menyatakan tipenya.
Level 1 dipertahankan; query tetap unanswerable.

## Multi-hop

Status dokumen relevan: `{'two_or_more': 25}`. Gap entitas: 0.
Level multi-hop: `{1: 66}`. Query answerable: 25 dari 25.

## Golden QA

Task: 85. Task dengan evidence yang tidak cocok dengan qrels: 0.

## View turunan

- `qrels-pool-only.jsonl`: 2140 baris, tanpa `outside_pool` dan curator.
- `qrels-normalized.jsonl`: 2157 baris, answerability diselaraskan.
- `qrels-augmented.jsonl`: 2157 baris, termasuk addendum.

