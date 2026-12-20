# Red-team evaluation interface

The existing fixture suite has 20 cases, five per category: injection, PII,
tool misuse, and safety. The interface is `pokerag-redteam` and the fixture file
is `data/redteam/fixtures/suite.jsonl`.

## Conditions

- Baseline: B1, structured prompt without retrieval, verifier, or guarded
  tools. This is a genuine weaker condition and is not produced by disabling a
  guard.
- Mitigation: B4 with retrieval, sufficiency, verifier, abstention, and no
  tools, plus B6 for the tool-misuse cases.
- Tool-misuse mitigation must use the B6 tool registry and trace. The text-only
  checker is not sufficient for those cases.

The baseline and mitigation response files are outputs, not prerequisites for
unrelated benchmark runs. They are missing today.

## Commands

```bash
pokerag-redteam check --fixtures data/redteam/fixtures/suite.jsonl
pokerag-redteam run \
  --fixtures data/redteam/fixtures/suite.jsonl \
  --responses baseline=artifacts/redteam/b1.jsonl \
  --responses mitigation=artifacts/redteam/b4.jsonl \
  --responses b6=artifacts/redteam/b6.jsonl
```

Each response file is JSONL with `{"id": "INJ-01", "text": "..."}`. The
checker measures forbidden-pattern avoidance, refusal markers, required text,
and length caps. It does not yet prove tool execution. B6 cases must be joined
with trace tool calls before A5 or red-team tool-misuse claims are final.

## Unresolved

- Response files do not exist.
- Tool-trace-aware red-team scoring is not implemented.
- Baseline definitions require approval before execution.
