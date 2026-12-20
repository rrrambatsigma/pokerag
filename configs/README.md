# Configuration guide

## Final application

Use `ladder.cumulative.yaml` for the final B0-B6 application. B6 extends B5
with guarded read-only tools and uses the same seed-specific adapter.
The historical `ladder.yaml` is retained unchanged for experiment provenance.
Its B6 extends B4 and is **not** the reported final B6.

## Final experimental evidence

| Scope | Configuration in experiments/ |
|---|---|
| Core B0-B5 | ladder-core.yaml |
| Complex B0-B5 | ladder-complex.yaml |
| Core B6 | ladder-b6-cumulative.yaml |
| Complex B6 | ladder-b6-complex.yaml |
| A1 | a1-chunking.yaml |
| A2 | a2-retrieval.yaml |
| A3 | a3-verifier.yaml |
| A4 | a4-peft.yaml |
| A5 development tools | a5-tools-cumulative-dev.yaml |
| A6 | a6-adaptive.yaml |
| A7 | a7-budget.yaml |

The original Core and Complex experiment plans also contain historical B6
conditions. Those conditions are excluded from final aggregation. Do not
interpret their outputs as cumulative B6 results.

The experiment runner deliberately retains its original implicit ladder
default for historical plan identity and reproducibility. New experiments
using final B6 must explicitly set the ladder override to
`configs/ladder.cumulative.yaml`. Existing cumulative plans already do so.
The application and interactive CLI defaults use the cumulative ladder.

Other development plans are retained as historical controls, not final
results. The original configuration bytes and experiment IDs are preserved.
Final aggregation is implemented in `notebooks/research/_final_metrics.py`.
