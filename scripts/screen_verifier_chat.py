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

ENDPOINT = "https://opencode.ai/inference/openai/v1/chat/completions"
MODEL = "deepseek-v4.1-flash"
MAX_TOKENS = 2048
TEMPERATURE = 0.2
TOP_P = 0.9

def api_key(root):
    key = os.environ.get("OPENCODE_API_KEY", "").strip()
    if not key and (root/".env").is_file():
        for line in (root/".env").read_text().splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() == "OPENCODE_API_KEY":
                key = value.strip().strip('"').strip("'")
    if not key:
        # A personal Console key can be shared by both routes, subject to workspace billing.
        from screen_verifier_api import api_key as go_key
        key = go_key(root)
    return key

def request_body(messages):
    return dict(model=MODEL, messages=messages, temperature=TEMPERATURE,
                top_p=TOP_P, max_tokens=MAX_TOKENS, stream=False)

def parse_response(result):
    choice = result["choices"][0]
    message = choice["message"]
    content = message.get("content")
    if not isinstance(content, str):
        content = ""
    return content, result.get("usage", {}), result.get("model"), choice.get("finish_reason"), result.get("id")

def complete(messages, key, session_id):
    req = urllib.request.Request(ENDPOINT, data=json.dumps(request_body(messages)).encode(),
        headers={"Authorization": "Bearer "+key, "Content-Type":"application/json",
                 "User-Agent":"PokeRAG-Verifier/1.0", "Accept":"application/json",
                 "x-opencode-session": session_id}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read(4096).decode("utf-8", errors="replace").replace(key, "[REDACTED]")
        raise RuntimeError(f"OpenCode Console HTTP {exc.code}: {detail[:1000]}") from None
    except urllib.error.URLError:
        raise RuntimeError("OpenCode Console connection failed") from None
    return parse_response(result)

def run(root=ROOT, conditions=("C0","C3","C4"), *, allow_external=False, allow_paid=False):
    if not allow_paid:
        raise ValueError("Explicit --allow-paid required: Console pay-as-you-go inference")
    from pokerag.llm.verify import parse_verdict
    session_id = "pokerag-verifier-" + uuid.uuid4().hex
    if not allow_external:
        raise ValueError("Explicit --allow-external required: frozen corpus passages will be sent to OpenCode Console")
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
        provider="opencode-console-metered",endpoint=ENDPOINT, cases_sha256=digest(cases),
        prompts_sha256={c:digest(p) for c,p in prompts.items()},
        sampling=dict(temperature=TEMPERATURE,top_p=TOP_P),seed=None,max_new_tokens=MAX_TOKENS,
        protocol="chat-completions-json-v1",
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
            raw,usage,returned_model,finish,request_id=complete(messages_for(case,prompt),key,session_id)
            elapsed=(time.perf_counter()-started)*1000
            verdict=parse_verdict(raw)
            row=dict(condition=condition,case_id=case["case_id"],expected=case["expected"],
                supported=verdict.supported,reason=verdict.reason,parse_mode=verdict.parse_mode,
                raw=raw,historical_supported=case["historical_supported"],
                historical_raw_equal=raw==case["historical_raw"],latency_ms=elapsed,
                input_tokens=usage.get("input_tokens",usage.get("prompt_tokens")),output_tokens=usage.get("output_tokens",usage.get("completion_tokens")),
                peak_allocated_mb=None,usage=usage,returned_model=returned_model,
                finish_reason=finish,request_id=request_id)
            rows.append(row)
            with (out/"verdicts.jsonl").open("a") as f:
                f.write(json.dumps(row,ensure_ascii=False)+"\n")
            print(condition,case["case_id"],row["supported"],row["parse_mode"],flush=True)
    (out/"summary.json").write_text(json.dumps({c:score([r for r in rows if r["condition"]==c]) for c in conditions},indent=2))
    print("Completed:",out,flush=True)
    return out

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--conditions",nargs="+",choices=list(PROMPTS),default=list(PROMPTS))
    parser.add_argument("--allow-external",action="store_true")
    parser.add_argument("--allow-paid",action="store_true")
    parser.add_argument("--probe",action="store_true")
    args=parser.parse_args()
    if len(set(args.conditions))!=len(args.conditions):
        parser.error("Duplicate condition")
    if not args.allow_paid:
        parser.error("Explicit --allow-paid required: Console pay-as-you-go inference")
    if args.probe:
        raw,usage,model,finish,request_id=complete(
            [{"role":"system","content":"Return exactly one JSON object with boolean supported and short reason. Use only EVIDENCE."},
             {"role":"user","content":"EVIDENCE: Two plus two equals four. QUESTION: Is two plus two four? ANSWER: Yes."}],
            api_key(ROOT), "pokerag-probe-"+uuid.uuid4().hex)
        print(json.dumps(dict(raw=raw,usage=usage,model=model,finish_reason=finish),indent=2))
    else:
        run(conditions=args.conditions,allow_external=args.allow_external,allow_paid=args.allow_paid)
