# Course requirement coverage

Status after WP-EXP-01. No final benchmark was executed.

| Requirement | Evidence | Status | Remaining gap |
|---|---|---|---|
| Corpus at least 300 documents | 386 documents, snapshot `5eda7c8e...`, document hash `bafddbd97471...`, source register `data/benchmark/source-register.csv` | Ready | None |
| Benchmark at least 100 queries | Core 100, Complex 20 | Ready | Lock is provisional |
| Qrels answerable and unanswerable | Core 85/15, Complex 17/3 | Provisional | Lock authorization and Core agreement review |
| Two blind annotators and adjudication | Aul/Rambat levels, adjudicator Meiva | Provisional | Core kappa 0.186, few resolution notes |
| Red-team 20 cases | 20 fixtures, 5 per category, hash `1308b936...` | Provisional | Baseline and mitigation responses missing |
| B0-B6 comparison | Configs and pipeline ready | Provisional | Final runs blocked, B5 blocked |
| Three independent runs | Matrix supports seeds 7/17/27 | Provisional | Not executed; deterministic index interpretation needs sign-off |
| Serving UI and API | API, UI, Inspector, dynamic B6 | Ready | Effective config parity with runner should be audited |
| Retrieval metrics | Recall, precision, MRR, binary and graded nDCG, span overlap/cover | Ready | Pool-only/augmented reporting must be explicit |
| Generation metrics | Abstain, coverage, citation precision/recall | Ready | Correctness/faithfulness need human judgments |
| Tool metrics | Selection, arguments, execution, unsafe calls, budget, temporal | Ready | A5 locked test set missing |
| Red-team metrics | Pattern/refusal checker | Provisional | Tool-trace integration missing |
| ADR and protocol | ADR set plus this protocol | Partial | WP-EXP protocol ADR and accountability table missing |
| Individual accountability | none | Missing | Add before submission |

## Essential remaining work

1. Lock and authorize benchmark qrels after review.
2. Acquire Golden QA final judgments and post-generation correctness judgments.
3. Resolve Core agreement or disclose it as a validity threat.
4. Provide approved B5 adapters and licensing, or mark A4 not run.
5. Build a locked tool test set.
6. Run red-team baseline and mitigation responses.
7. Run the authorized final matrix.
8. Write the final report and accountability table.

## Optional work

- A1 generation groundedness.
- A6 isolated components beyond dev.
- Additional A7 budgets.
- Model-based judge as a secondary check.
- WP-EXP-02 notebooks.
