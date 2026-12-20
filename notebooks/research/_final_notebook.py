"""Presentation helpers for the final, offline research notebooks.

Charts and tables use standard SVG/HTML MIME outputs. Jupyter can render them
without model dependencies. A sink is used by the offline notebook renderer.
"""
from pathlib import Path
from html import escape
from statistics import mean
import json
import math

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT/"artifacts/experiments/final-report-v1"
_SINK = None
COLORS = ("#446E9C","#247F78","#B47A39","#7C6EA5","#6A849D","#C46B58","#536278","#469F8B")
NAMES = {
    "ragas_correctness":"Answer correctness", "ragas_faithfulness":"Faithfulness",
    "false_refusal":"False refusal", "correct_abstention":"Correct abstention",
    "answer_coverage":"Answer coverage", "citation_precision":"Citation precision",
    "citation_doc_recall":"Citation document recall", "span_char_recall":"Span recall (char)",
    "span_char_precision":"Span precision (char)", "full_span_recall":"Full span recall",
    "passage_hit_precision":"Passage hit precision", "input_tokens":"Input tokens / query",
    "output_tokens":"Output tokens / query", "latency_p95_ms":"Active latency p95 (ms)",
    "latency_p50_ms":"Active latency p50 (ms)", "context_chars":"Context characters",
    "evidence_count":"Evidence count", "retry":"Retry rate", "tool_used":"Tool use rate",
    "tool_calls":"Tool calls / query", "repairs":"Repairs / query", "error":"Request error rate",
}
RATES=set(NAMES)-{"input_tokens","output_tokens","latency_p50_ms","latency_p95_ms",
                 "context_chars","evidence_count","tool_calls","repairs"}

def set_sink(sink):
    global _SINK
    _SINK=sink

def emit(mime,data):
    if _SINK is not None:
        _SINK(mime,data)
    else:
        from IPython.display import display, HTML, SVG
        display(SVG(data=data) if mime=="image/svg+xml" else HTML(data))

def load():
    return json.loads((REPORT/"summary.json").read_text())

def text(s):
    emit("text/html",f"<p style='font-size:14px'>{escape(str(s))}</p>")

def table(headers, rows):
    def cell(x):
        return escape(str(x))
    out=["<table style='border-collapse:collapse;font-size:13px;width:auto'>",
         "<thead><tr>"+ "".join(f"<th style='padding:7px 11px;border-bottom:2px solid #8293a3;text-align:left'>{cell(x)}</th>" for x in headers)+"</tr></thead><tbody>"]
    for row in rows:
        out.append("<tr>"+"".join(f"<td style='padding:5px 11px;border-bottom:1px solid #c8d0d8;text-align:left;white-space:nowrap'>{cell(x)}</td>" for x in row)+"</tr>")
    out.append("</tbody></table>")
    emit("text/html","".join(out))

def fmt(x,metric):
    if x is None: return "n/a"
    return f"{x:.3f}" if metric in RATES or metric.startswith("passage_") else f"{x:,.1f}"

def display_value(block,metric):
    n=block.get("expected")
    if n is not None:
        if not n: return "n/a (0 eligible)"
        if not block["scored"]: return f"Unavailable (0/{n})"
    if block["mean"] is None: return "n/a"
    out=fmt(block["mean"],metric)
    if block["sd"] is not None: out += " ± "+fmt(block["sd"],metric)
    if n is not None: out+=f" [n={block['scored']}/{n}]"
    return out

def condition_name(label):
    return label.split("/")[-1].replace("B6-cumulative", "B6")

def group_table(report,labels,metrics,*,slice_name=None):
    def group(k):
        x=report["groups"][k]
        return x["slices"][slice_name] if slice_name is not None else x
    table(["Condition"]+[NAMES.get(m,m) for m in metrics],
          [[condition_name(k)]+[display_value(group(k)["summary"][m],m) for m in metrics] for k in labels])
    text("Mean ± sample SD across seeds 7, 17, 27. RAGAS n counts scored eligible predictions. Missing scores are excluded within each seed, not set to zero. Partial coverage may introduce selection bias.")

def coverage(report,labels):
    table(["Condition","Correctness scored / eligible","Faithfulness scored / eligible"],
          [[condition_name(k)]+[f"{report['groups'][k]['summary']['ragas_'+m]['scored']}/{report['groups'][k]['summary']['ragas_'+m]['expected']}" for m in ("correctness","faithfulness")] for k in labels])

def provenance(report,labels):
    rows=[]
    for label in labels:
        rs=[r for r in report["provenance"] if r["group"]==label]
        rows.append([label.split("/")[0]+"/"+condition_name(label),rs[0]["experiment"],rs[0]["condition"],", ".join(f"{r['seed']}: {r['execution_sha256'][:10]}" for r in rs),", ".join(sorted({r["code"][:8] for r in rs})),rs[0]["qrels_sha256"][:10]])
    table(["Group","Experiment","Condition","Seed: execution hash","Code","Qrels hash"],rows)
    text("Full hashes and individual seed measurements: artifacts/experiments/final-report-v1/summary.json.")

def svg_text(x,y,s,*,size=12,bold=False,anchor="start",color="#263648"):
    return f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(s))}</text>'

def publish_svg(body,w,h,slug):
    svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img"><rect width="{w}" height="{h}" fill="white"/><g font-family="FreeSans, Arial, sans-serif">{body}</g></svg>'
    directory=REPORT/"charts"
    directory.mkdir(exist_ok=True)
    (directory/f"{slug}.svg").write_text(svg,encoding="utf-8")
    emit("image/svg+xml",svg)

def metric_name(metric):
    if metric.startswith("passage_") and "@" in metric:
        name,k=metric.removeprefix("passage_").split("@")
        return {"recall":"Recall","precision":"Precision","mrr":"MRR",
                "ndcg":"nDCG (binary)","ndcg_graded":"nDCG (graded)"}.get(name,name)+"@"+k
    return NAMES.get(metric,metric)

def bar_panels(report,labels,metrics,slug,*,slice_name=None, raw=None):
    """Report-sized grouped bars. Unlike-unit metrics get separate figures."""
    rates=all(m in RATES or m.startswith("passage_") for m in metrics)
    if not rates and len(metrics)>1:
        for metric in metrics:
            bar_panels(report,labels,[metric],slug+"-"+metric.replace("_","-"),
                       slice_name=slice_name,raw=raw)
        return
    data={}
    for label in labels:
        if raw is not None:
            data[label]=raw[label]
        else:
            block=report["groups"][label]
            if slice_name is not None: block=block["slices"][slice_name]
            data[label]=block["summary"]
    # Long ladders read more naturally as conditions, with metrics as the series.
    by_condition=len(metrics)==1 or len(labels)>5
    groups=labels if by_condition else metrics
    series=metrics if by_condition else labels
    single=len(series)==1
    vals=[data[l][m] for l in labels for m in metrics]
    if rates:
        top=1.0
    else:
        peak=max([1]+[v["mean"]+(v.get("sd") or 0) for v in vals if v["mean"] is not None])
        step=10**math.floor(math.log10(peak/4))
        step=next(x*step for x in (1,2,5,10,20) if x*step>=peak/4)
        top=4*step
    w=780
    x0=238 if not by_condition else 120
    x1=650
    bw=x1-x0
    row=27
    block=len(series)*row+16
    legend_h=0 if single else (42 if len(series)<=3 else 68)
    y0=18+legend_h+(32 if len(metrics)==1 else 0)
    plot_end=y0+len(groups)*block-12
    h=plot_end+66
    parts=[]
    if len(metrics)==1:
        parts.append(svg_text(18,25,metric_name(metrics[0]),size=19,bold=True))
    if not single:
        ncols=min(len(series),3 if by_condition else 4)
        if len(series)==4 and not by_condition:
            ncols=2
        for i,item in enumerate(series):
            xx=20+(i%ncols)*(w-40)/ncols
            yy=22+(i//ncols)*26
            title=metric_name(item) if by_condition else condition_name(item)
            parts.append(f'<rect x="{xx}" y="{yy-14}" width="16" height="16" fill="{COLORS[i]}"/>')
            parts.append(svg_text(xx+23,yy,title,size=17))
    for t in range(5):
        x=x0+bw*t/4
        parts.append(f'<line x1="{x}" y1="{y0-5}" x2="{x}" y2="{plot_end}" stroke="#d9dfe5"/>')
        value=top*t/4
        tick=f"{value:.2f}" if rates else f"{value:,.0f}"
        parts.append(svg_text(x,plot_end+23,tick,size=15,anchor="middle"))
    partial=False
    has_sd=False
    for j,group in enumerate(groups):
        y=y0+j*block
        label=condition_name(group) if by_condition else metric_name(group)
        parts.append(svg_text(x0-12,y+(len(series)*row)/2+5,label,size=16,anchor="end",bold=True))
        for i,item in enumerate(series):
            l,m=(group,item) if by_condition else (item,group)
            v=data[l][m]
            yy=y+i*row
            value=v["mean"]
            if value is None:
                msg="missing" if v.get("expected",0)>v.get("scored",0) else "n/a"
                parts.append(svg_text(x0+6,yy+18,msg,size=15,color="#687686"))
                continue
            incomplete=v.get("expected",0)>v.get("scored",0)
            partial|=incomplete
            color=COLORS[j%len(COLORS)] if single else COLORS[i%len(COLORS)]
            end=x0+bw*value/top
            parts.append(f'<rect x="{x0}" y="{yy}" width="{max(0,end-x0):.2f}" height="20" rx="2" fill="{color}"/>')
            sd=v.get("sd")
            if sd is not None and sd>0:
                has_sd=True
                left=x0+bw*max(0,value-sd)/top
                right=x0+bw*min(top,value+sd)/top
                parts.append(f'<path d="M {left} {yy+4} v 12 M {left} {yy+10} H {right} M {right} {yy+4} v 12" fill="none" stroke="#162638" stroke-width="1.6"/>')
            parts.append(svg_text(x1+13,yy+16,fmt(value,m)+("*" if incomplete else ""),size=16))
    note=[]
    if has_sd: note.append("Whiskers: ±1 sample SD across three seeds")
    if partial: note.append("* Partial score coverage")
    if note: parts.append(svg_text(18,h-12," | ".join(note),size=14,color="#435263"))
    publish_svg("".join(parts),w,h,slug)

def a2_table(report,k):
    methods=["dense","bm25","hybrid","hybrid-rerank"]
    metrics=[f"passage_{m}@{k}" for m in ("recall","precision","mrr","ndcg","ndcg_graded")]
    blocks=report["a2"]["conditions"]
    table(["Retrieval","Recall","Precision","MRR","nDCG binary","nDCG graded"],[[m]+[f"{blocks[m]['summary'][s]:.3f}" for s in metrics] for m in methods])
    raw={m:{s:{"mean":blocks[m]["summary"][s],"sd":None} for s in metrics} for m in methods}
    bar_panels(report,methods,metrics,f"a2-k{k}",raw=raw)

def training(report):
    rows=[]
    for t in report["training"]:
        rows.append([t["seed"],t["n_train"],t["n_val"],t["lora"]["rank"],f"{t['trainable_params']:,}",f"{t['peak_vram_gb']:.2f}",f"{t['elapsed_s']:.1f}",t["history"][-1]["val_loss"]])
    table(["Seed","Train","Val","Rank","Trainable params","Peak VRAM (GB)","Elapsed (s)","Final val loss"],rows)
    w,h=780,375
    parts=[]
    for panel,metric in enumerate(("train_loss","val_loss")):
        x0=75+panel*385
        y0=265
        parts.append(svg_text(x0,22,metric.replace("_"," ").title()+" (log scale)",size=18,bold=True))
        lower=-4.4
        upper=0.0
        def y(v): return y0-(math.log10(max(10**lower,v))-lower)/(upper-lower)*185
        for power in (-4,-3,-2,-1,0):
            yy=y(10**power)
            parts.append(f'<line x1="{x0}" x2="{x0+245}" y1="{yy}" y2="{yy}" stroke="#dce3e9"/>')
            parts.append(svg_text(x0-6,yy+4,f"1e{power}",size=15,anchor="end"))
        for epoch in (1,2,3):
            parts.append(svg_text(x0+(epoch-1)*117,y0+24,epoch,size=16,anchor="middle"))
        for i,t in enumerate(report["training"]):
            points=[(x0+(e["epoch"]-1)*117,y(e[metric])) for e in t["history"]]
            parts.append(f'<polyline points="{" ".join(f"{x},{yy}" for x,yy in points)}" fill="none" stroke="{COLORS[i]}" stroke-width="2.5"/>')
            for x,yy in points:
                parts.append(f'<circle cx="{x}" cy="{yy}" r="4" fill="{COLORS[i]}"/>')
    parts.append(svg_text(192,312,"Epoch",size=16,anchor="middle"))
    parts.append(svg_text(577,312,"Epoch",size=16,anchor="middle"))
    for i,t in enumerate(report["training"]):
        x=205+125*i
        parts.append(f'<rect x="{x}" y="345" width="16" height="16" fill="{COLORS[i]}"/>')
        parts.append(svg_text(x+23,359,f"seed {t['seed']}",size=16))
    publish_svg("".join(parts),w,h,"a4-training-loss")

def pareto(report,labels):
    rows=[]
    for label in labels:
        s=report["groups"][label]["summary"]
        rows.append((label,s["ragas_correctness"]["mean"],s["latency_p95_ms"]["mean"],s["input_tokens"]["mean"]))
    if any(q is None for _,q,_,_ in rows):
        text("Pareto frontier pending: answer correctness is incomplete for at least one condition. No partial frontier is reported.")
        return
    front=[a for a in rows if not any(b[1]>=a[1] and b[2]<=a[2] and (b[1]>a[1] or b[2]<a[2]) for b in rows)]
    table(["Condition","Correctness","p95 latency (ms)","Input tokens","Non-dominated (quality vs latency)"],[[l.split("/")[-1],f"{q:.3f}",f"{lat:,.1f}",f"{tok:,.1f}","Yes" if (l,q,lat,tok) in front else "No"] for l,q,lat,tok in rows])
    w,h=780,420
    lo=min(r[2] for r in rows)*.9
    hi=max(r[2] for r in rows)*1.1
    ymin=max(0,min(r[1] for r in rows)-.10)
    ymax=min(1,max(r[1] for r in rows)+.10)
    def point(row): return 95+(row[2]-lo)/(hi-lo)*610, 325-(row[1]-ymin)/(ymax-ymin)*265
    parts=[svg_text(18,25,"Answer correctness vs active latency",size=19,bold=True)]
    for i in range(5):
        y=325-i*265/4
        x=95+i*610/4
        parts.extend([f'<line x1="95" x2="705" y1="{y}" y2="{y}" stroke="#dce3e9"/>',svg_text(85,y+5,f"{ymin+(ymax-ymin)*i/4:.2f}",anchor="end",size=15),svg_text(x,350,f"{lo+(hi-lo)*i/4:,.0f}",anchor="middle",size=15)])
    for i,row in enumerate(rows):
        x,y=point(row)
        parts.append(f'<circle cx="{x}" cy="{y}" r="7" fill="{COLORS[i]}"/>')
        parts.append(svg_text(x+10,y-8,row[0].split("/")[-1],bold=True,size=17))
    parts.append(svg_text(400,390,"Mean seed-level p95 active latency (ms)",size=17,anchor="middle"))
    publish_svg("".join(parts),w,h,"a7-quality-cost")
