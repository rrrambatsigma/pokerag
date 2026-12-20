# Artifact readiness inventory

Last inspected after WP-EXP-01 implementation.

| Artifact | Path | Identity | Status |
|---|---|---|---|
| Corpus snapshot | `artifacts/corpus/pokerag-corpus-v2/documents.parquet` | 386 docs, snapshot `5eda7c8efc03f6fe1e892289093e04912854aa8addc28ead50cac700dc583e1c`, docs SHA `bafddbd9747161116f4522536d29f83b65845b831643be83d5959b121e5c1012` | Ready |
| Chunk fixed | `artifacts/corpus/pokerag-corpus-v2/chunks/fixed.parquet` | 11,642 units, SHA `f1ca70398e32ab71279ea92e8b5e9c2cc37971746ead0cf8bb6ccfaa889bb3f8`, index `75f6330e7f01...` | Ready |
| Chunk heading | `artifacts/corpus/pokerag-corpus-v2/chunks/heading.parquet` | 27,902 units, SHA `abc1c523d2798b48f5c86071ef9704cd7d8213e63bda041782888105e407ed05`, index `fa5a8dafad1e...` | Ready |
| Chunk hierarchical | `artifacts/corpus/pokerag-corpus-v2/chunks/hierarchical.parquet` | 28,786 child units, SHA `0cfd914448d51eddf5ea9365284556423b2f364f98342747f5e90b92492933a7`, index `6df736f91d34...` | Ready |
| Core queries | `../pokerag-annotator/data/queries.csv` | 100 queries, SHA `a3d2e7647696c080c3243ab8a69b293c81079868d6542bd7b766978c8a42f04a` | Ready, external repo |
| Core qrels augmented | `data/benchmark/qrels/test-core.jsonl` | 85 answerable / 15 unanswerable, 120 docs, 212 spans | Provisional, local only |
| Core qrels pool-only | `data/benchmark/qrels/test-core-pool.jsonl` | 83 with gold, 2 skipped, 106 docs, 195 spans | Provisional, local only |
| Complex queries | `../pokerag-annotator/data/complex-queries.csv` | 20 queries, SHA `091b88258e6a82b2b8ec56489c9c39db9255e7fd4dd36a93d618683e8a7a613c` | Ready, external repo |
| Complex qrels | `data/benchmark/qrels/test-complex.jsonl` | 17 answerable / 3 unanswerable, 43 docs, 103 spans | Ready, local only |
| Complex pool-only | `data/benchmark/qrels/test-complex-pool.jsonl` | 1 skipped, 38 docs, 91 spans | Provisional, local only |
| Benchmark lock | `data/benchmark/qrels/test.lock.json` | SHA `0cfc0ea50822f1c7...`, status provisional, unauthorized | Provisional |
| Source register | `data/benchmark/source-register.csv` | 386 rows, SHA `641931230c5bc22a...` | Ready |
| Core Golden QA | `artifacts/answers/core-golden-qa.json` | 100 tasks, 85/15, SHA `6ebb8f6fec28...` | Provisional, drafts |
| Complex Golden QA | `artifacts/answers/complex-golden-qa.json` | 20 tasks, 17/3, SHA `ca7a508b9432...` | Provisional, drafts |
| SFT v1 | `data/sft/` | 100 items, 258/42 examples | Pilot |
| SFT v2 | `data/sft/v2/` | 100 items, 249/51 examples, review pending | Provisional |
| Adapter B5-r7 | `artifacts/adapters/B5-r7` | SHA `e7af607792bc3761acedc2902a706c28ae110193af17388a4b6c813be8c5dd8b` | Pilot |
| Adapter B5-r17/r27 | missing | none | Blocked |
| Tool dev queries | `data/benchmark/tools/dev_tools.jsonl` | 15 queries, SHA `cf98f298f870...` | Development only |
| Red-team fixtures | `data/redteam/fixtures/suite.jsonl` | 20 cases, hash `1308b936109e...` | Fixtures only |
| Pilot runs | `artifacts/runs/B0-r00`, `B1-r00`, `B2-r00` | 20 queries each, dirty, fixed | Not final |
| Trace artifacts | `artifacts/traces/` | empty | Missing |
