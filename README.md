# PokéRAG

**Evidence-Grounded Pokémon Knowledge Assistant Using Hybrid and Adaptive Retrieval**

An academic retrieval-augmented generation (RAG) system for questions about
386 Pokémon species from Generations I-III. We investigate the effects of
retrieval, verification, parameter-efficient fine-tuning and guarded tools
on factual correctness, grounding and computational cost.

## Architecture

```mermaid
flowchart TD
    U[User] <--> F[React / TypeScript]
    F <--> A[FastAPI]
    A --> R[Adaptive retrieval]
    R <--> I[Qdrant + BM25]
    C[Revision-pinned Bulbapedia corpus] --> I
    R --> G[Qwen generator + PEFT + verifier]
    G <--> T[Guarded read-only tools]
    G --> A
    A -.-> E[Execution trace]
```

- Dense retrieval with BAAI/bge-m3, BM25, reciprocal rank fusion and reranking.
- Query planning, evidence sufficiency, bounded retry, verification and abstention.
- Qwen2.5-1.5B-Instruct with seed-specific QLoRA adapters.
- Read-only document version and generation checks.
- Chat, Inspector and Compare interfaces with offset-bound citations and traces.

## Quick start

Requires Docker Compose, an NVIDIA GPU with Container Toolkit, and authorized
local corpus/index artifacts. B5 and B6 also require approved adapters.
Follow the [deployment guide](docs/deployment.md) to prepare artifacts.
A fresh clone alone does not contain restricted artifacts.

```fish
cp .env.example .env
docker compose build
docker compose up -d qdrant
docker compose run --rm backend python scripts/migrate_qdrant.py \
    --config configs/index.serve.yaml --url http://qdrant:6333 --force-staging
docker compose run --rm backend python scripts/check_qdrant_parity.py \
    --config configs/index.serve.yaml --url http://qdrant:6333
docker compose up -d
```

Frontend: http://127.0.0.1:8090. API: http://127.0.0.1:8000.
Default serving variant: B4. Check backend health before using the UI.
Mock fallback is not live inference.

## Experimental design

Core: 100 questions (85 answerable, 15 unanswerable).
Complex: 20 questions (17 answerable, 3 unanswerable).
Both benchmarks are locked. Seeds: 7, 17, 27.

| Variant | Increment |
|---|---|
| B0 | Direct generation |
| B1 | Structured prompting and abstention policy |
| B2 | Dense heading-based retrieval |
| B3 | Hybrid retrieval, reranking and metadata filters |
| B4 | Planning, sufficiency, retry and verification |
| B5 | B4 plus generator-only QLoRA |
| B6 | B5 plus guarded tools and temporal checks |

A1-A7 investigate chunking, retrieval, verification, PEFT, tools,
adaptive retrieval and context budget. A5 includes a separate development
tool set of 15 questions.

## Results

Mean scores across three seeds, rounded to four decimal places.

| Variant | Core correctness | Core faithfulness | Complex correctness | Complex faithfulness |
|---|---:|---:|---:|---:|
| B0 | 0.2908 | N/A | 0.1424 | N/A |
| B1 | 0.2100 | N/A | 0.1438 | N/A |
| B2 | 0.5889 | 0.5054 | 0.3551 | 0.3736 |
| B3 | 0.5644 | 0.5368 | 0.3295 | 0.3426 |
| B4 | 0.6491 | 0.5064 | 0.3235 | 0.3773 |
| B5 | 0.6811 | 0.6917 | 0.3727 | 0.4434 |
| B6 | 0.5947 | 0.7891 | 0.3235 | 0.6895 |

B5 achieves the highest factual correctness on both benchmarks. B6 achieves
the highest faithfulness, but increases false refusal from 15.29% to 20.00%
on Core and from 13.73% to 17.65% on Complex.

B6 selects and executes the expected tool on 15/15 development questions,
matches arguments exactly on 14/15 and temporal targets on 13/15.
In controlled rule-based safety evaluation, B2 passes 19/20 fixtures and B6
passes 20/20. This does not establish end-to-end security.

Correctness uses RAGAS factual scoring (weights [1, 0]). Faithfulness measures
non-abstained answerable responses against retrieved passages, excluding tool
results. B0/B1 have no retrieved context. Complex B3/B4 each lack one
correctness score. Missing scores are excluded, not treated as zero.
Reference answers remain draft-status.

## Reproducibility

```fish
uv sync --extra dev --extra gpu --extra notebook
uv run pytest
uv run jupyter lab
```

Some tests require original local artifacts. The eight
[research notebooks](notebooks/README.md) contain saved outputs, coverage,
uncertainty and provenance. Regenerate from original local artifacts without
model inference:

```fish
python scripts/render_research_notebooks.py
```

See [configuration guide](configs/README.md) for final experiment mapping.
Final B6 uses the cumulative ladder. Historical B6 results are excluded.
Execution identities bind configuration, model revisions, query and qrels
hashes, seed and Git provenance. Locked test runs require authorization.

## Repository layout

| Path | Purpose |
|---|---|
| src/pokerag/ | Ingestion, indexing, retrieval, generation, tools, API and evaluation |
| frontend/ | React and TypeScript interface |
| configs/ | Runtime and experiment configurations |
| notebooks/research/ | Final experimental analysis |
| tests/ | Automated tests |
| scripts/ | Artifact preparation and evaluation |
| docs/adr/ | Architecture decisions |
| docs/experiments/ | Protocols and historical records |
| docs/legal/ | Data licensing and distribution policy |

## Data licensing and limitations

Bulbapedia content is attributed under CC BY-NC-SA 2.5. The project restricts
distribution of corpus text, derived SFT payloads, indexes and adapters pending
clearance. These artifacts are excluded from the final Git tree. Earlier
commits contain fact-derived training payloads, so repository access should
remain restricted pending clearance. See [data licence register](docs/legal/data-license.md).

Results are limited by the small Complex benchmark, draft reference answers,
automated judge uncertainty and differences between synthetic SFT evidence
and retrieved passages. The system is not a general-purpose temporal fact
checker or a guarantee of factual accuracy or security.

## Contributors

Natural Language Processing group project, Universitas Sebelas Maret.

- Aulia Rahma Bidayah
- Rambat Ungu Aryati
- Meiva Yusnita Amalia W.K
- Prayuda Afifan Handoyo
