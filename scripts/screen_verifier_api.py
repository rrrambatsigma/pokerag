"""Explicit opt-in API screening on the same frozen dev cases; no GPU required."""
import argparse
import hashlib
import json
import os
import time
import uuid
import urllib.request
import urllib.error
from screen_verifier import ROOT, PROMPTS, digest, messages_for, score
from build_verifier_cases import build

ENDPOINT = "https://opencode.ai/inference/go/systemone/v1/systemone"
MODEL = "gpt-6-luna-decision"
THRESHOLD = 0.5

def api_key(root):
    key = os.environ.get("OPENCODE_GO_API_KEY", "").strip()
    if not key and (root/".env").is_file():
        for line in (root/".env").read_text().splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() == "OPENCODE_GO_API_KEY":
                key = value.strip().strip('"').strip("'")
    if not key:
        raise RuntimeError("Set OPENCODE_GO_API_KEY in .env first")
    return key

def request_body(messages):
    # Move the original semantic rules to the typed question instructions.
    # JSON output and "do not mention rules" instructions are not applicable.
    rules = "\n".join(line for line in messages[0]["content"].splitlines()
                      if not line.startswith(("7. Return", "8. Do not")))
    return dict(model=MODEL, state=messages[1]["content"],
                questions={"supported": {"type":"noul", "instructions":rules +
                    "\nIs every claim in ANSWER supported under these rules? Evaluate ANSWER, not QUESTION."}})

def parse_decision(result):
    import math
    answer = result["answers"]["supported"]
    if answer["type"] == "refusal":
        return None
    probability = answer["noul"]
    if answer["type"] != "noul" or type(probability) not in (float,int) or not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Invalid noul response")
    return probability


def decision_fields(probability):
    if probability is None:
        return dict(supported=False, reason="Provider refused; no semantic verdict (fail closed)",
                    parse_mode="refusal", probability_supported=None, decision_status="refusal")
    return dict(supported=probability >= THRESHOLD,
                reason=f"Local threshold: P(supported)={probability:.6f}",
                parse_mode="json", probability_supported=probability, decision_status="decided")


def score_api(rows):
    # Existing FAR/FRR/accuracy describe the operational fail-closed policy.
    # Refusals are not evidence that an answer is unsupported.
    result = score(rows)
    decided = [r for r in rows if r["decision_status"] == "decided"]
    refused = len(rows) - len(decided)
    labeled = [r for r in rows if r["expected"] is not None]
    correct = sum(r["expected"] is not None and r["expected"] == r["supported"] for r in decided)
    result.update(refusals=refused, refusal_rate=refused/len(rows) if rows else None,
                  decision_coverage=len(decided)/len(rows) if rows else None,
                  decided_accuracy=score(decided)["accuracy"],
                  accuracy_refusals_as_errors=correct/len(labeled) if labeled else None)
    return result


def fetch_response(messages, key):
    req = urllib.request.Request(ENDPOINT, data=json.dumps(request_body(messages)).encode(),
        headers={"Authorization": "Bearer "+key, "Content-Type":"application/json",
                 "User-Agent":"PokeRAG-Verifier/1.0", "Accept":"application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read(4096).decode("utf-8", errors="replace").replace(key, "[REDACTED]")
        try:
            error = json.loads(detail).get("error", detail)
            if isinstance(error, dict):
                detail = str(error.get("message", error.get("type", "Unknown API error")))
            elif isinstance(error, str):
                detail = error
        except (ValueError, AttributeError):
            pass
        raise RuntimeError(f"OpenCode Go HTTP {exc.code}: {detail[:1000]}") from None
    except urllib.error.URLError:
        raise RuntimeError("OpenCode Go connection failed") from None
    return result


def complete(messages, key):
    result = fetch_response(messages, key)
    try:
        return parse_decision(result), result
    except (KeyError, TypeError, ValueError):
        answer = result.get("answers", {}).get("supported", {})
        raise ValueError(f"Unexpected Decision API answer: {json.dumps(answer, ensure_ascii=False).replace(key, '[REDACTED]')[:2000]}") from None


def run(root=ROOT, conditions=("C0","C3","C4"), *, allow_external=False):
    if not allow_external:
        raise ValueError("Explicit --allow-external required: frozen corpus passages will be sent to OpenCode Go")
    key = api_key(root)
    cases = build(root)
    path = root/"artifacts/verifier-screening"
    path.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in cases)
    frozen = path/"cases.jsonl"
    if frozen.exists() and frozen.read_text()!=payload:
        raise ValueError("Frozen case mismatch")
    frozen.write_text(payload)
    prompts = {c:(root/"configs/prompts"/PROMPTS[c]).read_text() for c in conditions}
    identity = dict(model_alias=MODEL, model=dict(model_id=MODEL,revision=None,device="remote"),
        provider="opencode-go",endpoint=ENDPOINT, cases_sha256=digest(cases),
        prompts_sha256={c:digest(p) for c,p in prompts.items()},
        sampling=None,seed=None,max_new_tokens=None, decision_threshold=THRESHOLD,
        protocol="systemone-noul-v2-refusal-aware",
        adapter=False,quantization="provider-managed",enable_thinking=None,
        parser_sha256=hashlib.sha256((root/"src/pokerag/llm/verify.py").read_bytes()).hexdigest(),
        request_sha256={c:digest(request_body(messages_for(cases[0],p))) for c,p in prompts.items()},
        runner_sha256=hashlib.sha256(__import__("pathlib").Path(__file__).read_bytes()).hexdigest())
    out=path/digest(identity)
    if out.exists():
        if (out/"summary.json").is_file():
            print("Existing completed run:",out,flush=True)
            return out
        archive = path / "_incomplete"
        archive.mkdir(exist_ok=True)
        destination = archive / (out.name + "-" + uuid.uuid4().hex[:12])
        out.rename(destination)
        print("Preserved incomplete run:",destination,flush=True)
    out.mkdir()
    (out/"identity.json").write_text(json.dumps(identity,indent=2))
    rows=[]
    for condition,prompt in prompts.items():
        for case in cases:
            started=time.perf_counter()
            probability,response=complete(messages_for(case,prompt),key)
            usage=response.get("usage",{})
            raw=json.dumps(response,ensure_ascii=False)
            elapsed=(time.perf_counter()-started)*1000
            decision=decision_fields(probability)
            row=dict(condition=condition,case_id=case["case_id"],expected=case["expected"],
                **decision, decision_threshold=THRESHOLD,
                raw=raw,historical_supported=case["historical_supported"],
                historical_raw_equal=raw==case["historical_raw"],latency_ms=elapsed,
                input_tokens=usage.get("input_tokens",usage.get("prompt_tokens")),output_tokens=usage.get("output_tokens",usage.get("completion_tokens")),
                peak_allocated_mb=None,usage=usage,returned_model=response.get("model"),
                finish_reason=None,request_id=response.get("id"))
            rows.append(row)
            with (out/"verdicts.jsonl").open("a") as f:
                f.write(json.dumps(row,ensure_ascii=False)+"\n")
            print(condition,case["case_id"],row["decision_status"],row["supported"],probability,flush=True)
    (out/"summary.json").write_text(json.dumps({c:score_api([r for r in rows if r["condition"]==c]) for c in conditions},indent=2))
    print("Completed:",out,flush=True)
    return out

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--conditions",nargs="+",choices=list(PROMPTS),default=list(PROMPTS))
    parser.add_argument("--allow-external",action="store_true")
    parser.add_argument("--probe",action="store_true",help="One synthetic request; print only answer and usage")
    args=parser.parse_args()
    if len(set(args.conditions))!=len(args.conditions):
        parser.error("Duplicate condition")
    if args.probe:
        key = api_key(ROOT)
        result = fetch_response([{"role":"system","content":"Evaluate the factual statement."}, {"role":"user","content":"Two plus two equals four."}], key)
        print(json.dumps({k:result.get(k) for k in ("model","answers","usage")},indent=2).replace(key,"[REDACTED]"))
    else:
        run(conditions=args.conditions,allow_external=args.allow_external)
