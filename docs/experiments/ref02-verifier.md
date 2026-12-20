> Historical development record. Diagnostic files referenced below are available in Git commit `9d7a9df`; they are not required for final evaluation.

# REF-02 verifier integration and extended development protocol

## Diagnostic pilot (diagnostics/ref02/03_verifier_integration)

Seed 7, original C0 prompts, Qwen2.5-1.5B generator and local verifier; remote DeepSeek V4.1 Flash verifier. Remote max tokens 2048 versus local 256; provider revision and seed cannot be pinned. All 19 paired controls and 38 trace/schema checks passed. Historical dirty-worktree artifacts are preserved.

| Variant | Local execution prefix | Remote execution prefix | Queries | Local/remote repairs | Mean latency local/remote (ms) | Remote cost USD |
|---|---|---|---:|---|---|---:|
| B4 | 14e576696146 | 10a5c32de70f | 4 | 1/2 | 3378.52/8266.27 | 0.00099066 |
| B6 | 0c44d5a2c507 | 439edf802c91 | 15 | 2/1 | 4117.09/6607.35 | 0.00267560 |

d001 unsupported claim avoided by abstention (no adjudicated gold); t011/t013 supported negative answers accepted; t014 wrong entity rejected, repaired answer blocked by temporal mismatch against Pichu tool result. Defer entity grounding to REF-04. No claim of aggregate accuracy superiority.

## Extended evaluation (diagnostics/ref02/04_extended_evaluation)

All 30 existing dev qrels, B4 verifier-off versus local (primary), local versus remote (supplementary), seed 7, unchanged C0 prompts, same retrieval and generator. Report 27 additional questions separately from q001/q021/q026 repeated controls. Do not use dev_filter paraphrases as independent facts or locked test. B6 tool set is already exhausted (15/15). Check paired controls before interpreting quality. Review final answers against reference and actual evidence; reference snippets can be incomplete. Record correctness, grounding and abstention independently, review uncertain cases manually; report repair, latency and metered cost. Canonical B4-B6 retain Qwen; DeepSeek is supplementary. Diagnose implementation defects, not optimize for a positive hypothesis. No adapter training.

Notebook defaults to load mode. Explicitly opt into dev mode, external evidence transfer and paid inference only for the first run.


## Extended results and closure

Execution prefixes: off 7e55af7fb80d, local b2383e76be12, remote 671e8b3f4b77; exact identities in ref02-extended-dev-v1/refs.jsonl. All paired controls passed; all 90 traces complete; counter, attempt, link, model and schema checks passed.

| Condition | Correct / 30 | Grounded yes / no / uncertain / n/a | Repairs | Abstain | Mean latency ms |
|---|---:|---|---:|---:|---:|
| Off | 24 | 19 / 10 / 1 / 0 | 0 | 0 | 1457.13 |
| Local | 24 | 19 / 10 / 1 / 0 | 0 | 0 | 2322.12 |
| Remote | 27 | 27 / 0 / 0 / 3 | 11 | 3 | 16023.59 |

Additional 27 questions: off/local correctness 21/27, grounding 18 yes and 9 no; remote correctness 24/27, grounding 24 yes and 3 abstentions. Three repeated controls all correct; off/local grounding one yes, one no (q026 misattributed quotation), one uncertain (q021 timing attribution); remote all grounded. Remote cost USD 0.00641121 for 41 verifier calls.

Review is a single, non-blinded assistant diagnostic judgment, not adjudicated benchmark labels. Correctness evaluates the requested fact, rejects incorrect or conflicting primary entities (including malformed Combusken name), and counts unnecessary abstentions as incorrect. Groundedness evaluates substantive claims and explicit evidence attributions; citation completeness is not scored. Abstentions have grounding n/a. q021 timing attribution is uncertain. Review records and actual generation messages: artifacts/experiments/ref02-extended-dev-v1/review-assistant-v1.csv; original empty template preserved. No aggregate claim beyond this dev set/seed.

Local accepted all 30 initial answers, with no repair; final texts identical to off. Remote changed 11 answers, eight accepted repairs and three unnecessary abstentions (q017/q018/q023, despite answer-bearing evidence). Cases q022/q024 demonstrate entity/relationship errors; q006/q009/q010 demonstrate unsupported elaboration. q026 is citation attribution rather than wrong core fact. Generator remains a repair bottleneck.

Decision: close REF-02 diagnostic exploration. Keep Qwen 2.5 1.5B and C0 in canonical B4-B6, max one repair, retain strict parser and instrumentation. DeepSeek is supplementary only, not part of canonical A3. No further verifier tuning on dev. Formal A3 remains on locked benchmark after freeze, not executed here. Diagnostic notebooks retained separately for audit; no new permanent notebooks.
