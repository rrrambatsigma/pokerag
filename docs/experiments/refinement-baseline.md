# Refinement baseline

Development only; historical code HEAD `374f7f35aaff6f7525f81a99ed8b946062a2d04c`, dirty worktree, seed 7. No final-test authorization. Preserve original runs under artifacts/experiments/_runs; do not rewrite them.

| Experiment | Condition | Execution SHA-256 |
|---|---|---|
| a3-verifier-diagnostic-dev-v1 | verifier-on | `7f5d2f6469b9524f77bca0fc578cfd2ef0d0e85591acc6f4b2e907c4019a5500` |
| a3-verifier-diagnostic-dev-v1 | verifier-off | `6b1cbf1dd5b2641c0eb42a8681cb897dd8bd5ea67ee6fcd85a4836d75a0f7301` |
| a5-tools-bundled-dev-v1 | B4 | `bbbaf44944f95e4c3e6a010811ce8605aa501b8824555f060a34d195c7366c0c` |
| a5-tools-bundled-dev-v1 | B6 | `7e3c0c3610e83f812f6fa809cfcc9dd00e5ca616fc74425b6ecfc36eebf467a3` |
| a6-adaptive-diagnostic-dev-v1 | fixed | `75285b73ea451686ffae0552522cfb758d2c37f16ac0f0ae1947e156009e7d22` |
| a6-adaptive-diagnostic-dev-v1 | adaptive | `7f5d2f6469b9524f77bca0fc578cfd2ef0d0e85591acc6f4b2e907c4019a5500` |
| a7-budget-diagnostic-dev-v1 | k3 | `f3b66a73ce608cab1d852bbc052ce4c3960c9a7748306a65ada68142ac6849bc` |
| a7-budget-diagnostic-dev-v1 | k5 | `7f5d2f6469b9524f77bca0fc578cfd2ef0d0e85591acc6f4b2e907c4019a5500` |
| a7-budget-diagnostic-dev-v1 | k10 | `d931f6de3977a1f597473c8e264ed42f07add4e073d241024c2cfb77303544b5` |

Executed notebooks backed up locally under artifacts/research-baseline/374f7f3/notebooks with SHA-256 manifest. Tracked notebooks are output-free and default to load mode.

## Observations and regression targets

- A3/A6/A7 d001: unsupported egg-group answer accepted after repair; no adjudicated gold. Require evidence-grounded answer or abstention; do not infer egg group from type. k=3/5/10 did not resolve failure.
- A6 q021: Celebi evidence present before unnecessary title-based retry; preserve answer and evaluate retry necessity. q001 level 16 and q026 level 17 are positive controls.
- A5 B6: 15/15 expected tool names and successful calls, 14/15 exact arguments, 13/15 temporal match. All calls wrapper-triggered. No observed authorization, budget or timeout violations. B4 vs B6 is bundled, not isolated.
- t001–t005: B6 answers match snapshot metadata; preserve. t011/t013: correct negative continuation rejected twice, then abstention. t014: wrong entity Pichu selected instead of Pikachu, accepted by verifier and temporal checker.
- Historical repair counts disagree: prediction and trace report one repair, request reports zero. Verification attempt numbering repeats the first index after repair. Do not retroactively modify historical artifacts.

## Limits

Purposive diagnostics, one seed, no independent aggregate answer-quality judgments. Do not use locked queries for refinement. Future runs need new execution identities; compare matched settings and retain positive controls.
