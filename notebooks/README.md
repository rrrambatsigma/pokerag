# Research notebooks

The eight notebooks in `research/` present the final experimental results.

| Notebook | Scope |
|---|---|
| 01_chunking | A1: chunking |
| 02_retrieval | A2: retrieval |
| 03_verifier | A3: verifier |
| 04_peft | A4: QLoRA |
| 05_tools | A5: guarded tools |
| 06_adaptive | A6: adaptive retrieval |
| 07_quality_cost | A7: context budget |
| 08_ladder_summary | Core and Complex B0-B6, safety |

The saved outputs can be inspected without running inference. To regenerate
them from the original local experiment artifacts, run from the repository root:

```fish
python scripts/render_research_notebooks.py
```

The renderer validates execution identities, artifact hashes, locked datasets
and RAGAS provenance. It requires the original local artifacts and annotation
query files, which are not all distributed with the repository. No model or
API calls are made. PNG export additionally requires librsvg.

Final B6 is cumulative (B5 plus guarded tools). Missing RAGAS scores remain
explicitly reported. Historical pilot and diagnostic notebooks are available
in Git commit `9d7a9df`.
