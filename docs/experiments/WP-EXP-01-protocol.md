# WP-EXP-01 — Experiment protocol and framework

Status: **provisional**. No locked final benchmark was executed.

## Approved scope

The framework materializes benchmark qrels, audits agreement, provides the
evaluator extensions, and runs a typed experiment matrix through the existing
shared execution pipeline. It does not train adapters, create WP-EXP-02
notebooks, or authorize final runs.

## Benchmark materialization

Source artifacts are never modified. Derived qrels live in
`data/benchmark/qrels/test-*.jsonl`, which is ignored because it repeats
annotation spans. The lock file is
`data/benchmark/qrels/test.lock.json` and contains hashes, counts, and provenance
only.

| Dataset | Answerable | Unanswerable | Skipped answerable | Gold docs | Gold spans |
|---|---:|---:|---:|---:|---:|
| Core augmented | 85 | 15 | 0 | 120 | 212 |
| Core pool-only | 85 | 15 | 2 | 106 | 195 |
| Complex augmented | 17 | 3 | 0 | 43 | 103 |
| Complex pool-only | 17 | 3 | 1 | 38 | 91 |

Core skipped queries are `q0050` and `q0076`. They remain answerable but have no
positive pool evidence, so they are excluded from the corresponding retrieval
denominator. They are not relabelled unanswerable. Complex skipped query is
`c0012` under pool-only because its positive evidence is curator-added.

Provenance rules:

- Core has 17 post-pool curator rows. They are supplementary evidence attached
  to the adjudicated annotator, not a second independent annotator.
- Complex has 12 curator additions that entered the blind pool before
  annotation. They remain part of the adjudicated evidence.
- Core and Complex provenance are therefore different and are reported
  separately.
- Offsets, document IDs, revision IDs, quotes, query identity, and relevance
  levels are checked against the frozen snapshot. Discrepancies are reported,
  never silently corrected.

The lock is `provisional` and `authorized: false`. Final execution is refused
until a separate approval changes it.

## Agreement

Core and Complex agreement use only rows with both original annotator levels.
Adjudicator rows and summaries are excluded.

| Dataset | Pair | Rows | Raw | Kappa unweighted | Kappa quadratic |
|---|---|---:|---:|---:|---:|
| Core | Aul vs Rambat | 2040 | 0.6132 | 0.1860 | 0.4270 |
| Complex | Aul vs Rambat | 420 | 0.8762 | 0.6850 | 0.8181 |

Quadratic weights are `w(i,j) = 1 - (i-j)^2 / (K-1)^2` with `K=3`.
Low Core agreement is reported as a validity threat. No label was changed.

## Evaluator definitions

Historical names are retained:

- `doc_recall@k`, `doc_mrr@k`, `doc_ndcg@k`.
- `doc_ndcg@k` remains binary.
- `span_hit@k` and `span_mrr@k` use minimal character overlap.

New or corrected names:

- `doc_precision@k`: relevant documents in top-k divided by `k`. Duplicate
  chunks from the same document count once.
- `doc_ndcg_graded@k`: document grade is the maximum level of its gold spans;
  gain is `2**level - 1`.
- `span_overlap@k`: mean fraction of each gold span covered by the union of
  retrieved hit intervals.
- `span_cover@k`: proportion of gold spans fully covered.
- `answer_coverage`: answered answerable queries divided by answerable queries.
- Tool metrics: selection, exact and subset argument correctness, execution,
  unauthorized calls, unexpected calls, unsafe calls, call-budget violations,
  timeout violations, temporal match, and abstention.

Unjudged passages are not known irrelevant. Citation overlap is not entailment.
Correctness and faithfulness require post-generation human judgments.

## Ladder protocol

B2-B6 use `heading`. B0/B1 have no retrieval metrics; they are reported as N/A,
not zero. Generation uses seeds 7, 17, 27. Retrieval is deterministic and is not
multiplied by seeds.

B5 is B4 plus an approved adapter. B6 is B4 plus tools and the B6 prompt. B5 has
only the seed-7 pilot adapter here, and licensing approval is still pending, so
B5 is provisional. B6 is not causally compared to B5.

## Ablation conditions

A1 is retrieval-only on development queries: fixed, heading, hierarchical.
A2 is heading-only: dense, BM25, hybrid, hybrid+reranker, with the same
pre-reranking candidate set. A3 is B4 verifier-on versus verifier-off; the
verifier is a separate role using the same base model. A4 is B4 versus B5 with
matched seeds; it is blocked by missing adapters and pending licensing. A5 is
B4 versus B6 as a bundled agentic comparison; the isolated tools-off condition
is provisional because `tools=false` currently also removes the agentic wrapper
and temporal checker. A6 is B4 fixed retrieval policy versus B4 adaptive policy.
A7 proposes evidence top-k 3, 5, 10 at candidate budget 20; these are dev
conditions, not finalized test settings.

## Execution identity and reuse

Execution identity includes code SHA and dirty flag, environment, stage,
dataset and query hashes, corpus/index identity, effective configuration,
prompt hashes, adapter, seed, trace mode, and execution protocol. Experiment
identity adds experiment ID and condition ID.

Completed runs live under `artifacts/experiments/_runs/<execution_sha256>/`.
An identical complete execution can be referenced by multiple experiments. The
canonical B4 baseline therefore does not need to be rerun for A3, A4, A6, or A7.

Reuse validates status, query IDs and order, prediction completeness, effective
configuration, qrels hash, and required artifacts. It never reuses merely
because a predictions file exists.

## CLI

```bash
pokerag-eval materialize
pokerag-eval verify-lock
pokerag-eval agreement
pokerag-eval golden-qa --task ... --qrels ... --source-qrels ... --dataset core
pokerag-eval tools --predictions ... --expected ...

pokerag-experiment --root . preflight configs/experiments/a2-retrieval-dev.yaml
pokerag-experiment --root . run configs/experiments/a2-retrieval-dev.yaml --dry-run
pokerag-experiment --root . run configs/experiments/a2-retrieval-dev.yaml
pokerag-experiment evaluate artifacts/experiments/a2-retrieval-dev-v1
pokerag-experiment aggregate artifacts/experiments/a2-retrieval-dev-v1
```

Final execution requires `--authorize-final <authorization-id>` after the lock is
marked locked and authorized.

## Gates

- Dataset and qrels identity must match.
- Final requires a locked, authorized benchmark and a clean working tree.
- Missing B5 adapters block only B5.
- Missing locked tool queries block only A5.
- Human judgments gate correctness/faithfulness reporting, not prediction
  generation.
- Red-team responses gate red-team reporting, not unrelated benchmark runs.
- Locked test results are never used to choose a configuration.

## Compute estimate

The first essential matrix is about 4,500 generation calls and 1,400
retrieval-only calls. On the 6 GB RTX 4050 this is roughly 10-15 hours without
failures, and 15-20 hours including Complex and reruns. Storage is small without
traces; selected traces add about 3.5-7 MB per 100 queries.

## Unresolved methodological decisions

1. Clean A5 tools-unavailable condition that preserves temporal and
   authorization policy.
2. Independent verifier definition for A3.
3. Acceptance of low Core agreement or a separate adjudication review.
4. Final Golden QA judgments and their rubric.
5. B5 adapter seeds and licensing approval.
6. Locked tool test set.
7. Final authorization of the benchmark lock.

## Dev smoke results

These are five-query framework checks on `data/benchmark/qrels/dev.jsonl`, not
research results and not test results.

A1 retrieval-only, hybrid without reranker:

| Strategy | Recall@5 | nDCG@5 | span_hit@5 |
|---|---:|---:|---:|
| fixed | 0.800 | 0.726 | 0.600 |
| heading | 1.000 | 0.852 | 1.000 |
| hierarchical | 1.000 | 0.852 | 1.000 |

A2 retrieval-only, heading:

| Method | Recall@5 | nDCG@5 | span_hit@5 |
|---|---:|---:|---:|
| dense | 1.000 | 0.852 | 1.000 |
| BM25 | 1.000 | 0.752 | 0.200 |
| hybrid | 1.000 | 0.852 | 1.000 |
| hybrid+reranker | 1.000 | 0.926 | 1.000 |

A3 execution plumbing was also validated on two dev queries with the real B4
pipeline, verifier-on and verifier-off. Each run wrote two predictions; the
manifests record `verifier: true` and `verifier: false` respectively. These are
plumbing outputs only and are not scored as an A3 result.

## Baseline reuse

The canonical B4 execution identity is identical in the ladder, A3 control, A4
control, and A6 adaptive condition for each seed. `preflight` prints the current
execution SHA for each condition; the value depends on code SHA, dirty state,
lock hash, and effective configuration, so it must be read from the current
checkout rather than copied into a document.

B5 seed 7 has a separate identity but is provisional because adapters 17/27 and
licensing are missing. A3 verifier-off, A6 fixed, A7 budgets, and A2 conditions
have distinct execution identities. Across the current specs, 82 matrix rows
produce 66 unique execution identities, 61 of which are active; the remaining
identities are provisional or blocked.

## Retrieval rescoring and A2 parity

A2 now uses identical pre-reranking candidate lists for `hybrid` and
`hybrid+reranker`. Source depth is 20, candidate depth is 20, and final
evaluation cutoffs are 5 and 10. The cutoffs are not the same thing as the
generation evidence budget.

Retrieval runs persist `top_hits` with chunk ID, document ID, offsets, score,
rank, and source. `pokerag-experiment rescore` can score those stored rankings
against `test-core.jsonl` and `test-core-pool.jsonl` without calling the
retriever again. Evaluation identity includes the run execution hash, qrels
hash, metric version, and cutoffs.

## Judgment binding

Human judgments must carry `execution_sha256` and `prediction_sha256`.
`prediction_sha256` is computed from query ID, answer text, abstention state,
and citations. A query-only legacy judgment is rejected unless
`--allow-legacy-judgments` is explicit, and it is reported as legacy-bound.
Correctness and supportedness are reported individually and require judgment.
Verifier acceptance, citation overlap, and the existence of a reference draft
are not independent correctness or faithfulness judgments.

The materialized Complex dataset has its own locked ladder spec,
`configs/experiments/ladder-complex.yaml`. It is unauthorized and has not been
run.

## Finalization corrections

The finalization patch adds:

- Locked authorization in `run_experiment` and `preflight`, not only in the CLI.
- A hard stage check: a locked dataset cannot be downgraded to dev, pilot, or smoke.
- Authorization bound to exact dataset paths, qrels/query hashes, snapshot,
  index versions, protocol, and clean code revision.
- Actual artifact hashes and artifact filenames in `run.json`.
- Validation of predictions, requests, evidence, trace, effective config, and
  retrieval eligibility before reuse and before evaluation.
- `evidence.jsonl` for every generation run, trace disabled by default.
- Stored `top_hits` in retrieval per-query results for rescoring.
- `pokerag-experiment rescore` for pool-only versus augmented qrels.
- Judgment binding to execution SHA, query ID, and prediction content hash.
- Cost metrics from manifest summaries and request records in evaluation and
  aggregation.
- Aggregate status for blocked, skipped, failed, and incomplete conditions.
- Complex ladder spec, locked and unauthorized.
- Adapter readiness checks for metadata, weights, base revision, seed, training
  dataset hashes, and approval.

`A5 tools-off` remains provisional because `tools=false` currently removes the
agentic wrapper and temporal checker. `B5` and `A4` remain provisional because
only the seed-7 pilot adapter exists, SFT v2 review export is absent, and
licensing approval is pending.

No final authorization file exists. No locked test query was executed.

## Locked authorization

Authorizations live in a separate file next to the lock:

```text
data/benchmark/qrels/test.lock.json
data/benchmark/qrels/test.authorization.json
```

The authorization file records `lock_sha256`, dataset paths and hashes,
snapshot, index versions, protocol, code SHA, approver, timestamp, and an
`authorization_id`. The CLI token is the `authorization_id`, not an arbitrary
file hash. The canonical payload includes approved `execution_sha256` and
`effective_config_sha256` lists, so changing overrides, limits, seed, or
protocol cannot inherit an approval. No authorization file exists in this work
package, so every locked spec is blocked even if its stage is downgraded.

## Execution versus evaluation identity

Execution identity covers code, environment, stage, dataset, qrels, snapshot,
index, effective model/retrieval/generation configuration, prompts, adapter,
seed, trace mode, and execution protocol.

Evaluation identity covers the run execution hash, qrels hash, judgment hash,
metric version, and cutoffs. The same predictions may be scored against
pool-only and augmented qrels without rerunning retrieval. `pokerag-experiment
rescore` reads stored ranked hits for this purpose.

## Evidence artifact

Every generation run writes `evidence.jsonl` even when tracing is disabled. It
records final evidence chunk IDs, document IDs, offsets, scores, ranks, snapshot,
index identity, retrieval mode, explicit skipped state for B0/B1, context
characters, and total model input tokens. It does not duplicate passage text.
The artifact is hashed in `run.json` and validated before reuse or evaluation.

## Micro-patch: authorization, judgments, rankings

Authorization IDs are recomputed from the canonical payload. Every approval
must bind at least one approved `execution_sha256`; an `effective_config_sha256`
list may be added as a second check but cannot replace the execution identity.
Effective configuration alone does not cover the dataset limit or query
selection, so a limit or query subset change cannot inherit an approval. Locked
input detection also checks known lock entries by path and content hash, so
removing the lock field or relabelling a locked split as dev does not make it
executable. A blocked or provisional condition is reported and skipped without
blocking unrelated ready conditions.

Legacy query-only judgments are bound to exactly one execution SHA. Conflicting
duplicate judgments invalidate the key instead of silently choosing the first.
Abstained predictions without a judgment have `supported_correct` and
`unsupported_correct` as `null`; automatic `false_refusal` remains separate.
Judgment applicability is explicit:

- `correct`, `supported`, `supported_correct`, and `unsupported_correct` use
  human-judged answerable queries as their denominator.
- `false_refusal` and `false_confident` use automatic answerability only.
- `citation_precision` and `citation_recall` use predictions with citations;
  `answer_coverage` uses answerable judged queries.
- Unjudged queries stay out of the mean; they are never counted as failures.

Stored rankings are keyed by query ID and checked against the qrels query text.
An explicitly observed `top_hits: []` is a valid empty result; a missing ranking
is rejected, not scored as zero recall. Rescoring rejects cutoffs beyond the
stored retrieval depth and reports `missing_queries`, `coverage`,
`skipped_queries`, and `unused_rankings`, so pool-only versus augmented
eligibility differences stay visible. The augmented run already captures the
full query-id set; pool-only scoring reuses those rankings and never reruns
retrieval.

Generation runs against legacy dev qrels are evaluated as
`generation-cost` with `quality_status: not_assessed_legacy_qrels`. Cost and
automatic behavior remain available; correctness, support, citation quality,
and answer coverage stay null.
