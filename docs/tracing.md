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
- `effective_config`, `canonical`. `ladder_conformity` and `research_protocol`
  live inside `effective_config`; values are `conforming`/`overridden` and
  `not_assessed` until WP-EXP-01 defines research protocols.
- `complete` and `instrumentation_errors`: recording failures never fail
  inference, but they mark the trace incomplete with a sanitized error.
- `planner`: original query, subqueries and whether planning was enabled.
- `attempts`: one entry per retrieval attempt with subquery executions, dense
  and BM25 results, per-source filtering, RRF fusion, deduplication, reranking,
  sufficiency and retry outcome.
- `generation_calls`: one entry per actual completion with kind, messages,
  sampling, max new tokens, adapter flags, raw output, parser mode, parsed
  result and token usage.
- `verification_attempts`: parsed verdict, temporal/tool consistency, decision,
  repair index, `model_call_id` and `candidate_call_id`. Raw verifier text stays
  only in its model-call record to avoid duplicate untruncated output.
- `tool_calls`: trigger, arguments, authorization, result, error.
- `citations_detail`: retrieved evidence, model-selected citations and display
  fallback kept separate.
- `resource_samples`: CUDA allocator and device samples at explicit boundaries,
  each with `label` and `scope` (`process` for shared GPU statistics).
- `run_timing`: `retrieval_ms`, `generation_ms`, `active_ms` and
  `elapsed_wall_ms`. `active_ms` is the sum of measured stages and excludes
  model loading and the offline inter-pass gap.
- `boundary_timing`: reserved for explicit boundary measurements.

Statuses are `completed`, `skipped`, `error` and `not_recorded`. A missing value
is `null` or listed in `not_recorded`; an empty list means the stage ran and saw
zero items.

## Ordering

Events are allocated at stage start with status `running`, then finalized with
their status and duration. A generation event is opened before the generator is
invoked and closed afterwards. Tool calls are emitted when the guarded loop
executes them. Verification events follow their verifier call. Model-call event
ids equal their `call_id`, so verification attempts and tool events reference
existing events. `stages` is a summary view maintained alongside the authoritative
`events` sequence; it contains one entry per stage, with no duplicate
completed/error pair for the same stage. Failed stages become `error`; there is no contradictory
completed event for the same stage.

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

Measured on the dev query set: 6-36 KB per query, up to about 72 KB when a B6
tool call and verification are present. Trace collection added no measurable
slowdown beyond noise (mean +-30 ms on ~2.2 s active queries). Passage text is not duplicated in retrieval traces;
only chunk ids and scores are stored and can be resolved from the snapshot.
