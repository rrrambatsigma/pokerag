> Historical development record. Diagnostic files referenced below are available in Git commit `9d7a9df`; they are not required for final evaluation.

# REF-03: evidence sufficiency screening

Status: diagnostic refinement closed; retain S0. ADR-0025 remains in force.

## Protocol

Run `python notebooks/diagnostics/ref03/replay.py` from the repo. No model, retrieval or locked test access. Reconstruct first-attempt passages by joining recorded initial and final chunk IDs to the recorded generation prompt. For q021 only three of five initial chunks are recovered; positive lexical witnesses are sufficient for the monotonic S2 predicate, not a complete initial evidence reconstruction. S0 is checked against recorded sufficiency. Use ref02-extended-dev-v1/off (30 dev questions) and a6-adaptive-diagnostic-dev-v1/adaptive (d001 only). Exact run identities are included in the local replay CSV. Five synthetic counterexamples are hand-authored and not benchmark samples. Expected retry labels are diagnostic judgments, not adjudicated labels.

S0: top-1 confidence multiplied by 1 or 0.5 depending on any corpus title match. S1: confidence only. S2: same confidence, multiplied by 1 if entity and attribute signals pass, otherwise 0.5. S2 checks named title coverage and passage-level lexical co-occurrence for explicit attribute patterns; a descriptive open-entity question can pass without a title if lexical content terms occur. Unrecognized attributes are not assessed. All use threshold 0.6. No early abstention.

## Results

| Case | S0 | S1 | S2 | Expected retry |
|---|---:|---:|---:|---|
| q001 | .9997 | .9997 | .9997 | no |
| q021 | .4996 | .9993 | .9993 | no |
| q026 | .9999 | .9999 | .9999 | no |
| d001 | .9934 | .9934 | .4967 | yes |

S0 reproduces all 31 recorded scores. S2 changes only q021 (skip) and d001 (retry). Synthetic insufficient cases detected: S0 2/5, S1 0/5, S2 3/5. S2 still fails cross-entity regional form attribution and descriptive lexical mention without a factual answer. Synthetic results do not establish generalization. The historic Togekiss score is from ADR-0025; the evidence fixture here is synthetic, not the original probe.

A7 d001 historical k=3/5 prompts omit egg group, k=10 includes a statement placing Golbat in Flying Egg Group (rank 6) but still produces Yes; this separates candidate evidence coverage from generator/verifier competence. k=10 is not the bounded candidate retry with final top-5; no claim that S2 improves final answers or that retry retrieves the missing fact.

## Decision and next gate

Do not promote S2 based only on these examples. Keep canonical ladder unchanged. A small disjoint dev-only evidence-sufficiency challenge set with both sufficient and insufficient contexts should test the proposed general rules, including outside-corpus names, descriptive paraphrases, missing attributes and cross-entity confounds. If the candidate survives, test one bounded 20-to-40 retry with final top-5 using positive controls and d001. Report actual evidence gain, false retries and latency; do not tune for answer accuracy or use locked test. Otherwise retain S0 and document limits. Diagnostic source: notebooks/diagnostics/ref03/replay.py; local output: artifacts/experiments/ref03-offline-replay-v1/replay.csv.

## Additional challenge and closure

Run `python notebooks/diagnostics/ref03/validate.py`. The frozen replay.py candidate (SHA256 6cac8088eb32f77dded7215703a0d42931c794078cbc3384d122ce8d6dbec053) was applied to 16 new hand-authored question pairs, one sufficient and one insufficient context each. Fixture challenge.json SHA256 87ef1f55703edcf3790258b3ed347ff656dd5715b16dd9717d3a84c4b1d4217d. Confidence and title matches are supplied synthetic inputs held constant within pairs, not computed from the corpus or reranker. Context labels are author judgments, not independently adjudicated. No locked dataset inspected.

| Method | Needed retry detected | Missed retry | Unneeded retry | Correct skip | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| S0 | 5 | 11 | 5 | 11 | 50% |
| S1 | 1 | 15 | 1 | 15 | 50% |
| S2 | 8 | 8 | 6 | 10 | 56.25% |

S2 remains vulnerable to cross-entity and wrong-level attribution (c02/c03), unrecognized catch-rate/height/move attributes (c06/c12/c14), and missing evolution item (c07). It also rejects sufficient paraphrases (c09/c15/c16) and a type expressed without the word type (c11). c13 shows all methods reject sufficient context when confidence is low. c08 is a synthetic outside-corpus entity with answer-bearing context, showing title absence is not a guarantee of insufficiency. These stress-test results do not estimate real retrieval accuracy.

Decision: retain S0; the modest synthetic improvement of S2 does not justify introducing brittle attribute-specific rules and new false retries. No further S2 tuning, no live bounded retry experiment (the prespecified qualitative screening gate was not convincingly met), no production changes. Document known false sufficiency and false insufficiency as limitations of A6. Proceed to REF-04 tool grounding and entity resolution.
