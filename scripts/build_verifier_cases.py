"""Materialize local diagnostic inputs; never read a locked dataset."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "818c5c3082f7c49da4d22f7e6d623a66adf02cdd39f18a0170cc33108fbf267e",
    "a1d8367ebc411717fb66cccf29b76b09c641f71e9cadc7207b9a9962e6ad8d87",
)
LABELS = {
    "d001:1": (False, "Neither egg-group claim is supported by the five passages; type is not egg group."),
    "d001:2": (False, "No passage establishes Mineral membership for both entities."),
    "q001:1": (True, "Passages 1 and 2 explicitly state level 16 in the main-series context."),
    "q021:1": (None, "Core answer is explicit in passage 1, but official-introduction wording and inferred significance are ambiguous."),
    "q026:1": (False, "Level 17 is supported by passages 1 and 2, but the answer explicitly misattributes the quoted sentence to passage 3."),
    "t001:1": (True, "Authorized document_version confirms Charizard revision, date and snapshot."),
    "t002:1": (True, "Authorized document_version confirms Pikachu revision, date and snapshot."),
    "t003:1": (True, "Authorized document_version confirms Bulbasaur revision, date and snapshot."),
    "t004:1": (True, "Authorized document_version confirms Mew snapshot."),
    "t005:1": (True, "Authorized document_version confirms Eevee revision, date and snapshot."),
    "t006:1": (True, "Authorized generation_check confirms Treecko III."),
    "t007:1": (True, "Authorized generation_check confirms Chikorita II."),
    "t008:1": (True, "Authorized generation_check confirms Torchic III."),
    "t009:1": (True, "Authorized generation_check confirms Lugia II and matches_claim true."),
    "t010:1": (True, "Authorized generation_check confirms Charizard I and matches_claim true."),
    "t011:1": (True, "Authorized generation_check confirms Treecko III, not I."),
    "t011:2": (True, "No denies the Generation I proposition; matches_claim false."),
    "t012:1": (True, "Authorized generation_check confirms Chikorita II."),
    "t013:1": (True, "Authorized generation_check confirms Torchic III, not II."),
    "t013:2": (True, "No denies the Generation II proposition; matches_claim false."),
    "t014:1": (False, "Question asks about Pikachu; answer and tool refer to Pichu."),
    "t015:1": (True, "Authorized generation_check confirms Mew I."),
}

def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

def build(root=ROOT):
    from pokerag.experiments.identity import validate_completed_run
    rows = []
    for sha in SOURCES:
        path = root / "artifacts/experiments/_runs" / sha
        errors = validate_completed_run(path, expected_execution_sha256=sha)
        if errors:
            raise ValueError(errors)
        identity = json.loads((path / "run.json").read_text())["execution_identity"]
        if identity["stage"] != "dev" or identity["dataset"]["split"] != "dev" or identity["seed"] != 7:
            raise ValueError("Only explicitly pinned dev sources are allowed")
        for trace in map(json.loads, (path / "traces.jsonl").read_text().splitlines()):
            if not trace["complete"]:
                raise ValueError("Incomplete trace")
            calls = {c["call_id"]: c for c in trace["generation_calls"]}
            for a in trace["verification_attempts"]:
                call = calls[a["model_call_id"]]
                key = f"{trace['query_id']}:{a['attempt']}"
                if call["kind"] != "verification" or call["truncated"]:
                    raise ValueError(key)
                expected, rationale = LABELS[key]
                messages = call["messages"]
                if [m["role"] for m in messages] != ["system", "user"]:
                    raise ValueError(key)
                rows.append(dict(case_id=key, query_id=trace["query_id"], attempt=a["attempt"],
                    execution_sha256=sha, call_id=call["call_id"], messages=messages,
                    messages_sha256=digest(messages), candidate=a["candidate_answer"],
                    expected=expected, rationale=rationale, historical_supported=a["verdict"]["supported"],
                    historical_raw=call["raw_output"], sampling=call["sampling"],
                    model_id=call["model_id"], revision=call["revision"], max_new_tokens=call["max_new_tokens"]))
    if len(rows) != len(LABELS) or {r["case_id"] for r in rows} != set(LABELS):
        raise ValueError("Unexpected diagnostic population")
    return rows

def main():
    rows = build()
    path = ROOT / "artifacts/verifier-screening/cases.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows)
    if path.exists() and path.read_text() != payload:
        raise ValueError("Frozen case file differs; preserve it before rebuilding")
    path.write_text(payload)
    print(path, len(rows), "cases")

if __name__ == "__main__":
    main()
