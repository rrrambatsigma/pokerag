"""Read-only artifact and plotting helpers for research notebooks.

No production metric or inference logic is implemented here.
"""
from pathlib import Path
import os
import json
import copy
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from pokerag.bench.manifest import git_state
from pokerag.core.hashing import sha256_file
from pokerag.experiments.identity import validate_completed_run

PALETTE = ["#4878A8", "#C18A40", "#16856B", "#8666AD"]

def root_dir():
    override = os.getenv("POKERAG_NOTEBOOK_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    for p in (Path.cwd(), *Path.cwd().parents):
        if (p / "configs/ladder.yaml").is_file():
            return p
    raise FileNotFoundError("Buka notebook dari repo PokeRAG.")

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]

def note(message):
    display(Markdown("**Catatan:** " + str(message)))

def setup():
    plt.rcParams.update({"figure.dpi":120, "font.size":10, "axes.spines.top":False,
        "axes.spines.right":False, "axes.grid":True, "axes.axisbelow":True, "grid.alpha":.16,
        "axes.titleweight":"bold", "figure.facecolor":"white", "axes.facecolor":"white"})

def finish(fig, caption):
    fig.text(.015,.012,caption,fontsize=8,color="#536274",wrap=True)
    fig.tight_layout(rect=(0,.09,1,1))
    plt.show()
    plt.close(fig)

def load_runs(root, experiment, conditions, kind):
    """Load exactly the referenced completed dev executions; never pick random runs."""
    ref_path = root / "artifacts/experiments" / experiment / "refs.jsonl"
    if not ref_path.is_file():
        note(f"{experiment}: hasil belum tersedia.")
        return {}
    runs = {}
    for ref in read_jsonl(ref_path):
        condition = ref.get("condition_id")
        if condition not in conditions or ref.get("outcome") not in {"executed","reused"}:
            continue
        sha = ref.get("execution_sha256")
        if not isinstance(sha,str) or len(sha)!=64 or any(c not in "0123456789abcdef" for c in sha):
            note(f"{condition}: execution SHA invalid.")
            continue
        path = root / "artifacts/experiments/_runs" / sha
        try:
            errors = validate_completed_run(path, expected_execution_sha256=sha)
            if errors:
                raise ValueError("; ".join(errors))
            sidecar = read_json(path / "run.json")
            ident = sidecar["execution_identity"]
            if sidecar["kind"] != kind or ident["stage"] != "dev" or ident["dataset"]["split"] != "dev":
                raise ValueError("Bukan run development dengan kind yang diharapkan.")
            if ident["seed"] not in (None,7):
                raise ValueError("Pilot ini hanya menggunakan seed 7 atau retrieval tanpa seed.")
            if condition in runs:
                raise ValueError("Referensi kondisi duplikat; pilih matrix yang eksplisit.")
            runs[condition] = {"sha":sha,"path":path,"identity":ident,"config":ident["effective_config"],
                               "manifest":read_json(path/"manifest.json")}
            r=runs[condition]
            if kind=="retrieval":
                result=read_json(path/"retrieval.json")
                mode=r["config"]["mode"]
                r.update(result=result, rows={x["query_id"]:x for x in result["modes"][mode]["per_query"]},
                         summary=result["modes"][mode]["summary"])
            else:
                for name in ("predictions","requests","evidence","traces"):
                    file=path/f"{name}.jsonl"
                    r[name]={x["query_id"]:x for x in read_jsonl(file)} if file.is_file() else {}
        except Exception as e:
            runs.pop(condition,None)
            note(f"{condition}: artefak ditolak ({e}).")
    return {c:runs[c] for c in conditions if c in runs}

def provenance(root,runs,experiment):
    head,dirty=git_state(root)
    rows=[]
    for c,r in runs.items():
        i=r["identity"]
        d=i["dataset"]
        cfg=r["config"]
        idx=cfg.get("index") or cfg.get("corpus") or {}
        rows.append(dict(condition=c,execution=r["sha"][:12],code=(i.get("code_sha") or "?")[:12],
                         state="current" if i.get("code_sha")==head and not i.get("code_dirty") else "historical",
                         dirty=i.get("code_dirty"),seed=i.get("seed"),n=len(d["query_ids"]),
                         qrels=d["qrels"]["sha256"][:12],index=str(idx.get("index_version"))[:12],
                         trace=i.get("trace_enabled")))
    display(Markdown(f"**{experiment} · artifact provenance**"))
    if rows:
        display(pd.DataFrame(rows).set_index("condition"))
    else:
        note("Tidak ada execution valid untuk ditampilkan.")
    print(f"Current HEAD: {head} | dirty: {dirty}")

def matched(runs, treatment):
    """Check the shared actual controls, ignoring only explicitly named treatment fields."""
    if len(runs)<2:
        return False
    signatures=[]
    for r in runs.values():
        i=r["identity"]; d=i["dataset"]; cfg=copy.deepcopy(r["config"])
        for key in ("canonical","ladder_conformity","research_protocol","overrides"):
            cfg.pop(key,None)
        for key in treatment:
            cfg.pop(key,None)
        if "planner" in treatment and "retrieval" in cfg:
            cfg["retrieval"].pop("planner",None)
        signatures.append(json.dumps([i["code_sha"],i["code_dirty"],i["environment"],
            i["trace_enabled"],i["seed"],d["queries"]["sha256"],d["qrels"]["sha256"],
            d["query_ids"],cfg],sort_keys=True))
    return len(set(signatures))==1

def caption(runs, label):
    return label+" | "+", ".join(f"{c}: {r['sha'][:8]}" for c,r in runs.items())

def run_dev(root,filename,mode):
    if mode=="load":
        return
    if mode!="dev" or filename not in {
        "a2-retrieval-dev.yaml","a3-verifier-dev-trace.yaml","a6-adaptive-dev.yaml",
        "a5-tools-bundled-dev.yaml","a7-budget-dev.yaml","a6-adaptive-diagnostic-dev.yaml",
        "a3-verifier-diagnostic-dev.yaml", "a7-budget-diagnostic-dev.yaml",
        "ref02-verifier-dev.yaml", "ref02-tools-dev.yaml",
        "ref02-deepseek-verifier-dev.yaml", "ref02-deepseek-tools-dev.yaml",
        "ref02-extended-dev.yaml"}:
        raise PermissionError("Hanya spec dev eksplisit yang diperbolehkan.")
    from pokerag.experiments.spec import load_spec
    from pokerag.experiments.guard import is_locked
    from pokerag.experiments.preflight import preflight
    from pokerag.experiments.runner import run_experiment
    spec=load_spec(root/"configs/experiments"/filename,root=root)
    if spec.stage!="dev" or is_locked(spec,root):
        raise PermissionError("Dataset tidak diizinkan.")
    previous=Path.cwd()
    try:
        os.chdir(root)
        report=preflight(spec,root=root,stage="dev")
        display(pd.DataFrame(report["matrix"])[["condition_id","ready","reasons"]])
        if report["ok"]:
            outcome=run_experiment(spec,root=root,stage="dev")
            display(pd.DataFrame(outcome["result"]["refs"])[["condition_id","outcome","reasons"]])
        else:
            note("Preflight gagal, tidak ada eksekusi.")
    finally:
        os.chdir(previous)

def heading_lookup(root,index_version,ids):
    """Read text only after matching actual index and chunk file hashes."""
    manifest=read_json(root/"artifacts/indexes/heading/manifest.json")
    if manifest.get("index_version")!=index_version:
        raise ValueError("Index version tidak cocok.")
    snapshot=manifest["snapshot"]
    paths=[root/"artifacts/corpus"/snapshot/"chunks/heading.parquet",
           root/"artifacts/raw/chunks/heading.parquet"]
    path=next((p for p in paths if p.is_file() and sha256_file(p)==manifest["chunks_sha256"]),None)
    if path is None:
        raise ValueError("Parquet tidak cocok dengan index manifest.")
    if not ids:
        return {}
    df=pd.read_parquet(path,filters=[("chunk_id","in",list(set(ids)))])
    return df.set_index("chunk_id").to_dict(orient="index")

def generation_frame(runs):
    rows=[]
    for condition,r in runs.items():
        for q,p in r["predictions"].items():
            req=r["requests"].get(q,{})
            ev=r["evidence"].get(q,{})
            v=p.get("verification") or {}
            rows.append({"condition":condition,"query_id":q,"text":p.get("text"),
                 "abstained":p.get("abstained"),"verified":p.get("verified"),
                 "supported":v.get("supported"),"reason":v.get("reason"),
                 "repairs":p.get("repairs"),"retried":p.get("retried"),
                 "sufficiency":p.get("sufficiency"),"titles":p.get("sufficiency_titles"),
                 "citations":len(p.get("citations") or []),
                 "evidence_count":len(ev["final_evidence"]) if "final_evidence" in ev else None,
                 "context_chars":ev.get("context_chars"),"latency_ms":req.get("latency_ms"),
                 "input_tokens":req.get("input_tokens"),"output_tokens":req.get("output_tokens")})
    return pd.DataFrame(rows)

def cost_plot(frame,runs,label):
    if frame.empty:
        return
    fig,axes=plt.subplots(1,3,figsize=(12,3.6))
    for ax,metric,title in zip(axes,["latency_ms","input_tokens","output_tokens"],
                              ["Active latency (ms)","Input tokens","Output tokens"]):
        pivot=frame.pivot(index="query_id",columns="condition",values=metric).reindex(columns=list(runs))
        pivot.plot.bar(ax=ax,color=PALETTE[:len(runs)],width=.75,legend=False,rot=0)
        ax.set_title(title); ax.set_xlabel("Query"); ax.set_ylabel("")
    axes[0].legend(frameon=False,fontsize=8)
    finish(fig,caption(runs,label+" · request measurements; loading/warmup excluded from active latency."))
