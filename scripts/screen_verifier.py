"""Local verifier-only screening; no retrieval, tools or adapter inference."""
from pathlib import Path
import argparse
import collections
import hashlib
import json
import time

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = {
    "C0": "verify_system.txt",
    "C3": "verify_system.v3-polarity.txt",
    "C4": "verify_system.v3-attribute.txt",
}

def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

def messages_for(case, prompt):
    if digest(case["messages"]) != case["messages_sha256"]:
        raise ValueError("Frozen message hash mismatch")
    if [m["role"] for m in case["messages"]] != ["system", "user"]:
        raise ValueError("Unexpected message roles")
    return [dict(role="system", content=prompt), dict(case["messages"][1])]

def score(rows):
    counts = collections.Counter()
    for row in rows:
        expected, actual = row["expected"], row["supported"]
        counts["valid"] += row["parse_mode"] == "json"
        counts["n"] += 1
        if expected is None:
            continue
        if type(expected) is not bool or type(actual) is not bool:
            raise ValueError("Non-boolean verdict")
        counts[("tp" if actual else "fn") if expected else ("fp" if actual else "tn")] += 1
    tp, tn, fp, fn = (counts[k] for k in ("tp","tn","fp","fn"))
    ratio = lambda a,b: a/b if b else None
    return dict(n=counts["n"], labeled=tp+tn+fp+fn, tp=tp, tn=tn, fp=fp, fn=fn,
        false_acceptance=ratio(fp,fp+tn), false_rejection=ratio(fn,fn+tp),
        accuracy=ratio(tp+tn,tp+tn+fp+fn), schema_compliance=ratio(counts["valid"],counts["n"]))

def model_settings(root, alias):
    import re
    import yaml
    data = yaml.safe_load((root/"configs/verifier-screening.yaml").read_text())["models"][alias].copy()
    thinking = data.pop("enable_thinking")
    if not re.fullmatch(r"[0-9a-f]{40}", data["revision"]):
        raise ValueError("Model revision must be pinned")
    if alias == "qwen3-1.7b" and thinking is not False:
        raise ValueError("Qwen3 screening requires non-thinking mode")
    quantized = data.pop("load_in_4bit", False)
    if type(quantized) is not bool or (quantized and data["device"] != "cuda"):
        raise ValueError("Invalid 4-bit configuration")
    return data, thinking, quantized

def run(root=ROOT, conditions=("C0","C3","C4"), model_alias="qwen2.5-1.5b"):
    from pokerag.llm.config import load_ladder, ModelRef
    from pokerag.llm.prompts import load_prompt_set
    from pokerag.llm.qwen import QwenGenerator
    from pokerag.llm.verify import parse_verdict
    import torch
    import transformers
    from build_verifier_cases import build
    cases = build(root)
    path = root / "artifacts/verifier-screening"
    path.mkdir(parents=True, exist_ok=True)
    frozen = path / "cases.jsonl"
    payload = "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in cases)
    if frozen.exists() and frozen.read_text() != payload:
        raise ValueError("Frozen case mismatch")
    frozen.write_text(payload)
    ladder = load_ladder(root/"configs/ladder.yaml")
    ladder.require_pinned()
    canonical = (root/"configs/prompts/verify_system.txt").read_text()
    for case in cases:
        if case["messages"][0]["content"] != canonical:
            raise ValueError("Canonical system prompt differs from source")
        if (case["model_id"],case["revision"],case["max_new_tokens"]) != (
            ladder.base_model.model_id, ladder.base_model.revision, 256):
            raise ValueError("Source model contract mismatch")
        if case["sampling"] != dict(seed=7,temperature=ladder.sampling.temperature,top_p=ladder.sampling.top_p):
            raise ValueError("Source sampling differs")
    variant = ladder.configs["B4"]
    prompt_set = load_prompt_set(root/variant.system_prompt,root/variant.user_prompt)
    prompts = {c:(root/"configs/prompts"/PROMPTS[c]).read_text() for c in conditions}
    settings, thinking, quantized = model_settings(root, model_alias)
    selected = ModelRef.model_validate(settings)
    # Only this screening instance receives the alternate chat-template option.
    class ScreeningGenerator(QwenGenerator):
        def complete(self, messages, **kwargs):
            if thinking is None:
                return super().complete(messages, **kwargs)
            from pokerag.llm.base import Completion
            prompt = self._tokenizer.apply_chat_template(
                list(messages), tokenize=False, add_generation_prompt=True,
                enable_thinking=thinking)
            inputs = self._tokenizer(prompt, return_tensors="pt").to(self._target)
            torch.manual_seed(self._seed)
            with torch.inference_mode():
                output = self._model.generate(
                    **inputs, max_new_tokens=kwargs["max_new_tokens"],
                    do_sample=self._sampling.temperature > 0,
                    temperature=self._sampling.temperature, top_p=self._sampling.top_p,
                    pad_token_id=self._tokenizer.eos_token_id)
            n = inputs["input_ids"].shape[1]
            return Completion(text=self._tokenizer.decode(output[0][n:], skip_special_tokens=True),
                              prompt_tokens=int(n), completion_tokens=int(output.shape[1]-n))
    model = ScreeningGenerator(selected, ladder.sampling, prompt_set, seed=7, load_in_4bit=quantized)
    quantization = "none"
    if quantized:
        import bitsandbytes
        if not getattr(model._model, "is_loaded_in_4bit", False):
            raise RuntimeError("Expected 4-bit model")
        quantization = dict(type="nf4", compute_dtype="float16", double_quant=True,
                            bitsandbytes_version=bitsandbytes.__version__)
    generation_defaults = model._model.generation_config.to_dict()
    identity = dict(model_alias=model_alias, enable_thinking=thinking,
        transformers_version=transformers.__version__, generation_defaults=generation_defaults,
        cases_sha256=digest(cases), prompts_sha256={c:digest(p) for c,p in prompts.items()},
        model=selected.model_dump(), sampling=ladder.sampling.model_dump(), seed=7,
        max_new_tokens=256, adapter=False, quantization=quantization, torch_version=str(torch.__version__),
        parser_sha256=hashlib.sha256((root/"src/pokerag/llm/verify.py").read_bytes()).hexdigest(),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    out = path / digest(identity)
    if out.exists():
        raise FileExistsError(f"Preserve existing output: {out}")
    out.mkdir()
    (out/"identity.json").write_text(json.dumps(identity,indent=2))
    rows = []
    for condition,prompt in prompts.items():
        torch.cuda.reset_peak_memory_stats()
        for case in cases:
            started = time.perf_counter()
            completion = model.complete(messages_for(case,prompt),max_new_tokens=256,use_adapter=False)
            elapsed = (time.perf_counter()-started)*1000
            verdict = parse_verdict(completion.text)
            row = dict(case_id=case["case_id"],condition=condition,expected=case["expected"],
                supported=verdict.supported,reason=verdict.reason,parse_mode=verdict.parse_mode,
                raw=completion.text, historical_supported=case["historical_supported"],
                historical_raw_equal=completion.text==case["historical_raw"],
                latency_ms=elapsed,input_tokens=completion.prompt_tokens,output_tokens=completion.completion_tokens,
                peak_allocated_mb=torch.cuda.max_memory_allocated()/1024**2)
            rows.append(row)
            with (out/"verdicts.jsonl").open("a") as f:
                f.write(json.dumps(row,ensure_ascii=False)+"\n")
        print(condition,score([r for r in rows if r["condition"]==condition]),flush=True)
    summary = {c:score([r for r in rows if r["condition"]==c]) for c in conditions}
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print("Completed:",out,flush=True)
    return out

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",choices=["qwen2.5-1.5b","qwen3-1.7b","qwen2.5-3b"],default="qwen2.5-1.5b")
    parser.add_argument("--conditions",nargs="+",choices=list(PROMPTS),default=list(PROMPTS))
    args=parser.parse_args()
    if len(set(args.conditions)) != len(args.conditions):
        parser.error("Duplicate condition")
    run(conditions=args.conditions, model_alias=args.model)
