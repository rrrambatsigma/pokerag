"""Execute final offline research notebooks using their actual Python cells.

Usage: python scripts/render_research_notebooks.py
Requires only stdlib. Regenerates the aggregate, then executes each notebook
and persists real HTML/SVG outputs. A normal Jupyter Run All also works.
"""
from pathlib import Path
import contextlib
import io
import json
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT/"notebooks/research"
sys.path.insert(0,str(NOTEBOOKS))
import _final_metrics as metrics
import _final_notebook as presentation

def render(path):
    nb=json.loads(path.read_text())
    namespace={"__name__":"__main__"}
    execution_count=0
    for i,cell in enumerate(nb["cells"]):
        if cell["cell_type"]!="code":
            continue
        execution_count+=1
        output=[]
        def sink(mime,data):
            output.append({"output_type":"display_data","data":{mime:data,"text/plain":"Rendered "+mime},"metadata":{}})
        presentation.set_sink(sink)
        stream=io.StringIO()
        try:
            with contextlib.redirect_stdout(stream):
                exec(compile("".join(cell["source"]),f"{path.name}:cell-{i+1}","exec"),namespace)
        except Exception:
            raise RuntimeError(f"Execution failed: {path.name}, cell {i+1}\n{traceback.format_exc()}") from None
        finally:
            presentation.set_sink(None)
        if stream.getvalue():
            output.insert(0,{"output_type":"stream","name":"stdout","text":stream.getvalue()})
        cell["outputs"]=output
        cell["execution_count"]=execution_count
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+"\n",encoding="utf-8")
    temp.replace(path)
    print(f"Executed {path.name}: {execution_count} code cells")

def main():
    import argparse
    import os
    import shutil
    import subprocess
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete", action="store_true", help="Reject incomplete RAGAS coverage before rendering final outputs.")
    args=parser.parse_args()
    os.chdir(ROOT)
    report=metrics.main()
    incomplete=[f"{name}/{metric}" for name,block in report["groups"].items()
                for metric in ("ragas_correctness","ragas_faithfulness")
                if block["summary"][metric]["scored"]!=block["summary"][metric]["expected"]]
    if args.require_complete and incomplete:
        raise SystemExit("Incomplete RAGAS scores: "+", ".join(incomplete))
    for path in sorted(NOTEBOOKS.glob("0[1-8]_*.ipynb")):
        render(path)
    # Export report-ready PNGs at 2x resolution if librsvg is available.
    if shutil.which("rsvg-convert"):
        charts=presentation.REPORT/"charts"
        for path in sorted(charts.glob("*.svg")):
            subprocess.run(["rsvg-convert","--zoom=2",str(path),"-o",str(path.with_suffix(".png"))],check=True)
        print(f"Exported {len(list(charts.glob('*.png')))} PNG charts to {charts}")

if __name__=="__main__":
    main()
