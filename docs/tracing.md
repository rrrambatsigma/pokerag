# Execution tracing

Trace v2 records what the shared execution pipeline actually did. It never
re-runs retrieval, reranking, generation, verification or tools to fill gaps.

## Enabling

Offline:

```bash
pokerag-generate --variant B4 --queries queries.csv --trace
```

Only then does the runner write `traces.jsonl` next to `predictions.jsonl` and
`requests.jsonl`. The manifest gains an additive block:

```json
"trace": {
  "enabled": true,
  "schema": "v2",
  "path": "traces.jsonl",
  "count": 30,
  "bytes": 1024,
  "sha256": "..."
}
```

API: send `include_trace: true` in the chat request. The response gets a
top-level `trace` field; otherwise `trace` is `null`. Traces are not persisted
or shared between requests.

## Contract

`pokerag.llm.trace.ExecutionTrace` v2 keeps the v1 summary fields and adds:

- `trace_id`, `run_id`, `query_id`, ordered `events` with `seq`, `event_id`,
  `parent_id`, status and timing.
- `effective_config`, `canonical`, `ladder_conformity`, `research_protocol`.
- `planner`: original query, subqueries and whether planning was enabled.
- `attempts`: one entry per retrieval attempt with subquery executions, dense
  and BM25 results, per-source filtering, RRF fusion, deduplication, reranking,
  sufficiency and retry outcome.
- `generation_calls`: one entry per actual completion with kind, messages,
  sampling, max new tokens, adapter flags, raw output, parser mode, parsed
  result and token usage.
- `verification_attempts`: raw and parsed verdict, temporal/tool consistency,
  decision and repair index.
- `tool_calls`: trigger, arguments, authorization, result, error.
- `citations_detail`: retrieved evidence, model-selected citations and display
  fallback kept separate.
- `resource_samples`: CUDA allocator and device samples at explicit boundaries.
- `run_timing`: active execution time, excluding model loading and offline
  inter-pass gaps.

Statuses are `completed`, `skipped`, `error` and `not_recorded`. A missing value
is `null` or listed in `not_recorded`; an empty list means the stage ran and saw
zero items.

## Ordering

Events are appended in execution order. A generation event precedes its model
calls; tool calls are emitted when the guarded loop executes them, between the
completions that surround them. Verification events follow their model call.
Stage events in `stages` mirror the same execution for backward compatibility.

## Collection

- `TraceRecorder` is request-scoped and isolated through `contextvars`.
- Retrieval uses `RetrievalObserver`; `Retriever.search` reports dense, BM25,
  filtering, fusion and selection without changing ranking.
- `CrossEncoderReranker` reports the input order, every cross-encoder score, the
  full sorted list and the selected top-k.
- `QwenGenerator.complete` reports every actual completion, including calls made
  by tools, verification and repair.
- Parser decisions are attached to the model call that produced the output.
- `ExecutionPipeline` assembles attempts, generation events, tool events,
  verification events and citations.

## Privacy and size

Messages and raw completions are stored because they are the actual model
input/output. Credentials, environment variables, GPU tensors and hidden
reasoning are never recorded. `POKERAG_TRACE_MAX_CHARS` can cap stored raw
output; truncation records the original size, stored size and a flag.

Typical trace size on the dev query set is 6-36 KB per query depending on
verification and tools. Passage text is not duplicated in retrieval traces;
only chunk ids and scores are stored and can be resolved from the snapshot.
