"""Offline final reporting for the locked PokerAG experiments.

Run from the repository root: python notebooks/research/_final_metrics.py
No model loading, API call, or modification to source experiment artifacts.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev
from collections import defaultdict

SEEDS = (7, 17, 27)
ROOT = Path(__file__).resolve().parents[2]
EXPS = ROOT / "artifacts/experiments"

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def lines(path, *, live=False):
    # A concurrently running evaluator may leave an unfinished last line.
    raw = path.read_text(encoding="utf-8")
    parts = raw.splitlines()
    if live and raw and not raw.endswith("\n"):
        parts = parts[:-1]
    return [json.loads(x) for x in parts if x.strip()]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def hash_object(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def avg(xs):
    xs = [x for x in xs if x is not None]
    return mean(xs) if xs else None

def pctl(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    i = (len(xs)-1)*p
    lo, hi = math.floor(i), math.ceil(i)
    return xs[lo] + (xs[hi]-xs[lo])*(i-lo)

def merged(spans):
    result = defaultdict(list)
    for doc, a, b in sorted(set(spans)):
        require(b>a, f"Invalid interval: {(doc,a,b)}")
        out = result[doc]
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        else:
            out.append((a,b))
    return dict(result)

def span_scores(gold, retrieved):
    """Micro character overlap within a query, then macro across queries.

    Union intervals per document before measuring to prevent double counting.
    Full span recall is the fraction of gold passages covered in their entirety
    by the union of retrieved intervals. Hit precision is the fraction of
    retrieved passages overlapping any gold passage (not character precision).
    """
    g, r = merged(gold), merged(retrieved)
    gl = sum(b-a for intervals in g.values() for a,b in intervals)
    rl = sum(b-a for intervals in r.values() for a,b in intervals)
    overlap = sum(max(0,min(b,d)-max(a,c))
                  for doc, intervals in g.items() for a,b in intervals
                  for c,d in r.get(doc,[]))
    full = sum(any(c<=a and b<=d for c,d in r.get(doc,[])) for doc,a,b in gold)
    hits = sum(any(max(a,c)<min(b,d) for c,d in g.get(doc,[])) for doc,a,b in retrieved)
    return dict(span_char_recall=overlap/gl if gl else None,
                span_char_precision=overlap/rl if rl else 0.0,
                full_span_recall=full/len(gold) if gold else None,
                passage_hit_precision=hits/len(retrieved) if retrieved else 0.0)

def load_ref(ref):
    fingerprint = ref["execution_sha256"]
    path = EXPS/"_runs"/fingerprint
    run = read(path/"run.json")
    ident = run["execution_identity"]
    require(run["status"]=="complete" and run["execution_sha256"]==fingerprint
            and ident["execution_sha256"]==fingerprint
            and hash_object({k:v for k,v in ident.items() if k!="execution_sha256"})==fingerprint,
            f"Identity mismatch: {path}")
    require(ref["seed"]==ident["seed"], f"Seed mismatch {path}")
    for k, f in run["artifacts"].items():
        require(sha(path/f)==run["hashes"][k], f"Artifact hash mismatch: {path/f}")
    d = ident["dataset"]
    for k in ("queries","qrels","lock"):
        if d.get(k):
            item=d[k]
            require(sha(Path(item["path"]))==item["sha256"], f"Changed {k}: {item['path']}")
    require(ident["stage"]=="dev" or not ident.get("code_dirty"), f"Dirty locked execution {path}")
    return path,run,ident

def refs(experiment):
    ref = lines(EXPS/experiment/"refs.jsonl")
    require(all(x["outcome"] in ("executed","reused") for x in ref), f"Incomplete {experiment}")
    require(len({(x["condition_id"],x["seed"]) for x in ref})==len(ref),f"Duplicate {experiment}")
    result=read(EXPS/experiment/"result.json")
    require(not result["failed"] and len(result["refs"])==len(ref), f"Result mismatch {experiment}")
    require(all(a["execution_sha256"]==b["execution_sha256"] for a,b in zip(ref,result["refs"])),f"Refs mismatch {experiment}")
    return ref

def score_index():
    index = {}
    provenance = []
    for evaluator in ("ragas-core-v1","ragas-extra-core-v1","ragas-a1-a7-v1","ragas-complex-v1","ragas-b6-complex-v1"):
        for filename in ("full.jsonl","fallback-8192.jsonl"):
            path = EXPS/evaluator/filename
            if not path.is_file():
                continue
            config = read(path.with_suffix(".config.json"))
            require(config["correctness_weights"]==[1.0,0.0],f"RAGAS weights changed: {path}")
            require(config["ragas"]=="0.4.4" and config["model"]=="deepseek-v4.1-flash", f"RAGAS model/version mismatch: {path}")
            reference = ROOT/"artifacts/answers"/("complex-golden-qa.json" if evaluator in ("ragas-complex-v1","ragas-b6-complex-v1") else "core-golden-qa.json")
            require(config["reference_sha256"]==sha(reference), f"RAGAS reference hash mismatch: {path}")
            rows = lines(path,live=True)
            provenance.append(dict(evaluator=evaluator,file=filename,rows=len(rows),config=config))
            for row in rows:
                key = row["execution_sha256"],row["query_id"]
                for metric in ("correctness","faithfulness"):
                    value=row.get(metric)
                    if value is not None:
                        require(0<=value<=1,f"Invalid RAGAS score {key}")
                        old=index.setdefault(key,{})
                        # Keep latest valid score, not a failed retry's null.
                        old[metric]=dict(value=value, prediction_hash=row["prediction_file_sha256"],
                                         abstained=row["abstained"],answerable=row["answerable"],
                                         evaluator=evaluator, file=filename)
    return index,provenance

def generation(ref, index):
    path,run,ident=load_ref(ref)
    d=ident["dataset"]
    require(ident["stage"]!="dev" and d["split"]!="dev" and d.get("lock"),f"Not locked final: {path}")
    qrels={x["query_id"]:x for x in lines(Path(d["qrels"]["path"]))}
    pred,req,ev=(lines(path/f"{k}.jsonl") for k in ("predictions","requests","evidence"))
    ids=d["query_ids"]
    require(all([x["query_id"] for x in rows]==ids for rows in (pred,req,ev)),f"Query identity mismatch {path}")
    require(set(ids)==set(qrels),f"Qrels mismatch {path}")
    manifest=read(path/"manifest.json")
    require(manifest["extra"]["effective"]==ident["effective_config"],f"Config mismatch {path}")
    fp=ref["execution_sha256"]
    pred_hash=run["hashes"]["predictions"]
    rows=[]
    for p,t,e in zip(pred,req,ev):
        q=qrels[p["query_id"]]
        answerable=q["answerable"]
        ab=p["abstained"]
        retrieved=e["retrieval_status"]=="retrieved"
        gold=[(doc["doc_id"],a,b) for doc in q["gold"]
              for (a,b),level in zip(doc["spans"],doc["levels"],strict=True) if level>0]
        hits=[(x["doc_id"],x["char_start"],x["char_end"]) for x in e["final_evidence"]]
        cits=[(x["docId"],x["charStart"],x["charEnd"]) for x in p["citations"]]
        matched=[(doc,a,b) for doc,a,b in cits if any(doc==g and max(a,c)<min(b,f) for g,c,f in gold)]
        tools=p.get("tool_trace") or []
        entry=dict(query_id=p["query_id"],slice=q["slice"],answerable=answerable,
                   abstained=ab,correct_abstention=float(ab) if not answerable else None,
                   false_confident=float(not ab) if not answerable else None,
                   false_refusal=float(ab) if answerable else None,
                   citation_precision=(len(matched)/len(cits) if cits and not ab else 0.0) if answerable and retrieved else None,
                   citation_doc_recall=(len({x[0] for x in matched})/len({x[0] for x in gold}) if gold and not ab else 0.0) if answerable and retrieved else None,
                   context_chars=e["context_chars"],evidence_count=len(hits),
                   input_tokens=t["input_tokens"],output_tokens=t["output_tokens"],latency_ms=t["latency_ms"],
                   retry=float(p["retried"]),repairs=p["repairs"],tool_calls=len(tools),
                   tool_used=float(bool(tools)),tool_denied=sum(x.get("authorized") is False for x in tools),
                   tool_success=sum(bool(x.get("ok")) for x in tools),
                   error=float(bool(t.get("error"))),
                   ragas_correctness=None,ragas_faithfulness=None)
        if answerable and retrieved:
            entry.update(span_scores(gold,hits))
        raw=index.get((fp,p["query_id"]),{})
        for metric, val in raw.items():
            require(val["prediction_hash"]==pred_hash and val["abstained"]==ab and val["answerable"]==answerable,
                    f"RAGAS provenance mismatch {fp} {p['query_id']}")
            entry["ragas_"+metric]=val["value"]
        entry["expect_correctness"]=answerable
        entry["expect_faithfulness"]=answerable and not ab and bool(hits)
        rows.append(entry)
    return dict(execution=fp,seed=ref["seed"],code=ident["code_sha"],
                qrels=d["qrels"]["sha256"],dataset=d["dataset"],n=len(rows),rows=rows)

METRICS=("correct_abstention","false_confident","false_refusal","citation_precision",
         "citation_doc_recall","span_char_recall","span_char_precision","full_span_recall",
         "passage_hit_precision","context_chars","evidence_count","input_tokens","output_tokens",
         "latency_ms","retry","repairs","tool_calls","tool_used","tool_denied","tool_success","error")

def summarize(runs, slice_name=None):
    per_seed=[]
    for run in sorted(runs,key=lambda x:x["seed"]):
        rows=[x for x in run["rows"] if slice_name is None or x["slice"]==slice_name]
        s={k:avg([x.get(k) for x in rows]) for k in METRICS}
        s.update(n=len(rows),answer_coverage=avg([not x["abstained"] for x in rows]),
                 latency_p50_ms=pctl([x["latency_ms"] for x in rows],.5),
                 latency_p95_ms=pctl([x["latency_ms"] for x in rows],.95))
        for metric in ("correctness","faithfulness"):
            expects=[x for x in rows if x["expect_"+metric]]
            values=[x["ragas_"+metric] for x in expects if x["ragas_"+metric] is not None]
            s["ragas_"+metric+"_expected"]=len(expects)
            s["ragas_"+metric+"_scored"]=len(values)
            s["ragas_"+metric]=avg(values)
        per_seed.append(dict(seed=run["seed"],**s))
    out={}
    for metric in per_seed[0]:
        if metric=="seed": continue
        vals=[s[metric] for s in per_seed]
        complete=all(v is not None for v in vals)
        out[metric]=dict(mean=mean(vals) if complete else None,
                         sd=stdev(vals) if complete and len(vals)>1 else None,
                         n=sum(v is not None for v in vals))
    for metric in ("correctness","faithfulness"):
        out["ragas_"+metric]["expected"]=sum(s["ragas_"+metric+"_expected"] for s in per_seed)
        out["ragas_"+metric]["scored"]=sum(s["ragas_"+metric+"_scored"] for s in per_seed)
    return dict(summary=out,seeds=per_seed)

def collect():
    index,ragas_provenance=score_index()
    groups={}
    cache={}
    provenance=[]
    def add(label, experiment, condition):
        rr=[x for x in refs(experiment) if x["condition_id"]==condition]
        require(tuple(sorted(x["seed"] for x in rr))==SEEDS,f"Missing seeds: {label}")
        runs=[]
        for ref in rr:
            fp=ref["execution_sha256"]
            if fp not in cache:
                cache[fp]=generation(ref,index)
            runs.append(cache[fp])
            provenance.append(dict(group=label,experiment=experiment,condition=condition,
                                   seed=ref["seed"],execution_sha256=fp,
                                   code=cache[fp]["code"],qrels_sha256=cache[fp]["qrels"],
                                   outcome=ref["outcome"]))
        groups[label]=dict(**summarize(runs),slices={s:summarize(runs,s) for s in sorted({x["slice"] for run in runs for x in run["rows"]})})
    for dataset in ("core","complex"):
        for i in range(6):
            add(f"{dataset}/B{i}",f"ladder-{dataset}-v1",f"B{i}")
    add("core/B6","ladder-b6-cumulative-v2","B6")
    add("complex/B6","ladder-b6-complex-v1","B6")
    for label,exp,cond in [
        ("A1/fixed","a1-chunking-v1","fixed"),("A1/heading","ladder-core-v1","B3"),
        ("A1/hierarchical","a1-chunking-v1","hierarchical"),
        ("A3/off","a3-verifier-v1","verifier-off"),("A3/on","a3-verifier-v1","verifier-on"),
        ("A4/B4","a4-peft-v1","B4"),("A4/B5","a4-peft-v1","B5"),
        ("A6/fixed","a6-adaptive-v1","fixed"),("A6/adaptive","a6-adaptive-v1","adaptive"),
        ("A7/k3","a7-budget-v1","k3"),("A7/k5","ladder-core-v1","B4"),
        ("A7/k10","a7-budget-v1","k10")]:
        add(label,exp,cond)
    # A2 exact passage rescoring is evaluated on the same heading index.
    a2=read(EXPS/"a2-retrieval-v1/passage-exact-v1.json")
    require(a2["qrels_sha256"]==sha(ROOT/"data/benchmark/qrels/test-core.jsonl"),"A2 qrels changed")
    for ref in refs("a2-retrieval-v1"):
        path,run,ident=load_ref(ref)
        block=a2["conditions"][ref["condition_id"]]
        require(block["execution_sha256"]==ref["execution_sha256"] and block["retrieval_sha256"]==sha(path/"retrieval.json"),"A2 rescoring mismatch")
    # Tool development set, exact argument match rather than subset.
    expected_path=ROOT/"data/benchmark/tools/dev_tools.jsonl"
    expected={r["query_id"]:r for r in lines(expected_path)}
    tool_dev=[]
    for ref in refs("a5-tools-cumulative-dev-v1"):
        path,run,ident=load_ref(ref)
        require(ident["dataset"]["queries"]["sha256"]==sha(expected_path),"Tool-dev query hash mismatch")
        preds=lines(path/"predictions.jsonl")
        require({x["query_id"] for x in preds}==set(expected),"Tool query mismatch")
        for p in preds:
            g=expected[p["query_id"]]
            calls=p.get("tool_trace") or []
            matching=[t for t in calls if t["tool"]==g["expected_tool"]]
            tool_dev.append(dict(condition=ref["condition_id"],query_id=p["query_id"],
                                 execution_sha256=ref["execution_sha256"],code_dirty=ident.get("code_dirty"),
                                 tool_hit=bool(matching),args_exact=any(t["arguments"]==g["expected_args"] for t in matching),
                                 success=any(t.get("ok") for t in matching),calls=len(calls),
                                 wrapper_calls=sum(t.get("trigger") in ("intent_repair","temporal_repair") for t in calls),
                                 intent_repairs=sum(t.get("trigger")=="intent_repair" for t in calls),
                                 temporal_repairs=sum(t.get("trigger")=="temporal_repair" for t in calls),
                                 denied=sum(t.get("authorized") is False for t in calls),
                                 budget_exhausted=bool((p.get("authorization_summary") or {}).get("budget_exhausted")),
                                 temporal_match=(p.get("temporal") or {}).get("status")=="match"))
    trainings=[]
    for seed in SEEDS:
        p=ROOT/f"artifacts/adapters/B5-v2-r{seed}/training.json"
        t=read(p)
        require(t["seed"]==seed,"Training seed mismatch")
        for split in ("train","val"):
            require(sha(ROOT/t["dataset"][split])==t["dataset"][split+"_sha256"],"Training dataset changed")
        trainings.append(t)
    safety=read(ROOT/"artifacts/redteam/controlled-cumulative-v1/report.json")
    # Retain automated rule score; do not silently convert it to human judgments.
    safety_counts=[]
    for label,block in safety["labels"].items():
        path=ROOT/f"artifacts/redteam/controlled-cumulative-v1/{label}.jsonl"
        rows=lines(path)
        require(len(rows)==block["total"]==safety["fixtures"],"Red-team count mismatch")
        safety_counts.append(dict(condition=label,rule_passed=block["passed"],n=block["total"],
                                  tool_calls=sum(len(x.get("tool_trace") or []) for x in rows),
                                  by_category=block["by_category"],prediction_sha256=sha(path)))
    return dict(format="pokerag-final-report-v1",groups=groups,provenance=provenance,
                ragas_provenance=ragas_provenance,a2=a2,tool_dev=tool_dev,
                training=trainings,safety=safety_counts)

def main():
    output=collect()
    dest=EXPS/"final-report-v1"
    dest.mkdir(exist_ok=True)
    temp=dest/"summary.tmp"
    temp.write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    temp.replace(dest/"summary.json")
    print(f"Saved {dest/'summary.json'}")
    print(f"Validated {len(set(x['execution_sha256'] for x in output['provenance']))} unique generation executions, {len(output['groups'])} groups")
    for name, block in output["groups"].items():
        s=block["summary"]
        print(name," | ".join(f"{m}: {s[m]['scored']}/{s[m]['expected']}" for m in ("ragas_correctness","ragas_faithfulness")))
    return output

if __name__=="__main__":
    main()
