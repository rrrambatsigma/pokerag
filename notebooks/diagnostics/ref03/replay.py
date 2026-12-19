#!/usr/bin/env python3
"""Development-only replay. No retrieval, LLM, or locked test access."""
import csv
import hashlib
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ART = ROOT / "artifacts/experiments"
THRESHOLD = 0.6

def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def norm(text):
    return " ".join(re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKD", text.casefold())))

def contains(text, phrase):
    return f" {norm(phrase)} " in f" {norm(text)} "

def descriptive(question):
    # Conservative open-entity question class, not a specific fact or answer.
    return bool(re.match(r"^(?:which|what) (?:pokemon|pokémon) (?:is|are) (?:the|a|an)\b", question, re.I))

# Broad signals, not answer extraction; only explicitly requested attributes.
ATTRIBUTES = (
    (r"\begg group\b", r"\begg groups?\b"),
    (r"\b(?:what|which) type\b", r"\b(?:dual type|type)\b"),
    (r"\b(?:what|which) level\b", r"\blevel\s+\d+\b"),
    (r"\bmega evolve\b", r"\bmega evolv\w*\b"),
    (r"\bevolv\w*\b", r"\bevolv\w*\b"),
    (r"\bclone\b", r"\bclon\w*\b"),
    (r"\bancient relative\b", r"\bancient relative\b"),
    (r"\bgame mascot\b", r"\bgame mascot\b"),
)

def score(question, titles, confidence, passages):
    r = max(0.0, min(1.0, confidence))
    s0 = round(r * (1 if titles else 0.5), 4)
    s1 = round(r, 4)
    text = " ".join(passages)
    entity_ok = all(contains(text, t) for t in titles) if titles else descriptive(question)
    attrs = [pattern for trigger, pattern in ATTRIBUTES if re.search(trigger, norm(question))]
    # Each named entity must co-occur with each attribute in at least one passage.
    if attrs and titles:
        attribute_ok = all(any(contains(p, t) and re.search(a, norm(p)) for p in passages)
                           for t in titles for a in attrs)
    else:
        attribute_ok = all(re.search(a, norm(text)) for a in attrs)
    # For descriptive queries without explicit title, demand lexical content coverage.
    if not titles and descriptive(question):
        terms = set(norm(question).split()) - {"which","what","pokemon","is","are","the","a","an","of","in","to","for","and"}
        attribute_ok = attribute_ok and all(contains(text, t) for t in terms)
    s2 = round(r * (1 if entity_ok and attribute_ok else 0.5), 4)
    return s0, s1, s2, entity_ok, attribute_ok

def replay(exp, condition, questions, wanted=None):
    ref = next(r for r in read_jsonl(ART / exp / "refs.jsonl") if r["condition_id"] == condition)
    sha = ref["execution_sha256"]
    for t in read_jsonl(ART / "_runs" / sha / "traces.jsonl"):
        q = t["query_id"]
        if wanted is not None and q not in wanted:
            continue
        if not t.get("complete"):
            raise ValueError("Incomplete trace: " + q)
        first = t["attempts"][0]
        first_ids = [h["chunk_id"] for h in first["final_evidence"]]
        final_ids = [h["chunk_id"] for h in t["retrieval"]["final_evidence"]]
        call = next(x for x in t["generation_calls"] if x["kind"] == "initial_generation")
        prompt = call["messages"][-1]["content"]
        evidence = prompt.split("EVIDENCE\n",1)[1].rsplit("\n\nQUESTION\n",1)[0]
        blocks = re.split(r"(?m)^\[\d+\] [^\n]+\n", evidence)[1:]
        assert len(blocks) == len(final_ids)
        lookup = dict(zip(final_ids, blocks, strict=True))
        passages = [lookup[x] for x in first_ids if x in lookup]
        titles = first["titles"] or []
        r = first["final_evidence"][0]["score"] if first_ids else 0.0
        s0,s1,s2,ent,attr = score(questions[q], titles, r, passages)
        assert abs(s0-first["sufficiency"]) < 0.00011
        # Missing initial chunks: positive witnesses remain valid for monotonic checks;
        # negative decisions cannot be established without every passage.
        complete = len(passages) == len(first_ids)
        if not complete and not (ent and attr):
            s2 = None
        yield dict(query_id=q, question=questions[q], source="historical_trace", execution_sha256=sha,
            initial_chunks=len(first_ids), recovered_chunks=len(passages), title_matches=";".join(titles),
            top1=r, s0=s0, s1=s1, s2=s2, entity_coverage=ent, attribute_coverage=attr,
            retry_s0=s0<THRESHOLD, retry_s1=s1<THRESHOLD,
            retry_s2=None if s2 is None else s2<THRESHOLD,
            historical_retry=first["retry_triggered"], expected_retry=q=="d001",
            note="Initial evidence complete" if complete else "Positive witness from shared initial/final chunks; not full initial evidence")

def main():
    qs = {r["query_id"]:r["query"] for r in read_jsonl(ROOT/"data/benchmark/qrels/dev.jsonl")}
    diag = {r["query_id"]:r["query"] for r in read_jsonl(ROOT/"data/benchmark/diagnostics/a6-diagnostic-dev.jsonl")}
    rows = list(replay("ref02-extended-dev-v1","off",qs))
    rows += list(replay("a6-adaptive-diagnostic-dev-v1","adaptive",diag,{"d001"}))
    assert len(rows)==31 and len({r["query_id"] for r in rows})==31
    # Synthetic edge cases, NOT actual retrieval outputs or independent test samples.
    fixtures = [
        ("synthetic_missing_title","What type is Togekiss?",[],.936,["Togepi evolves into Togetic, which evolves into Togekiss. Togepi is a Fairy-type Pokemon."],True),
        ("synthetic_missing_entity","Are Geodude and Golbat both in the Mineral egg group?",["geodude","golbat"],.99,["Geodude belongs to the Mineral Egg Group."],True),
        ("synthetic_cross_entity","What type is Galarian Zapdos?",["zapdos"],.99,["Kantonian Zapdos is Electric/Flying type. Galarian Zapdos has red feathers."],True),
        ("synthetic_wrong_attribute","What egg group is Geodude in?",["geodude"],.99,["Geodude is Rock/Ground type."],True),
        ("synthetic_descriptive_mention","Which Pokemon is the guardian of Ilex Forest?",[],.99,["A guardian statue stands in Ilex Forest. No Pokemon is identified."],True),
    ]
    for q,question,titles,r,ps,expected in fixtures:
        s0,s1,s2,ent,attr=score(question,titles,r,ps)
        rows.append(dict(query_id=q,question=question,source="synthetic",execution_sha256="",
            initial_chunks=len(ps),recovered_chunks=len(ps),title_matches=";".join(titles),top1=r,
            s0=s0,s1=s1,s2=s2,entity_coverage=ent,attribute_coverage=attr,
            retry_s0=s0<THRESHOLD,retry_s1=s1<THRESHOLD,retry_s2=s2<THRESHOLD,
            historical_retry="",expected_retry=expected,note="Hand-authored counterexample; no model or retriever run"))
    out=ART/"ref03-offline-replay-v1"
    out.mkdir(exist_ok=True)
    with (out/"replay.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    for row in rows:
        print(row["query_id"],row["s0"],row["s1"],row["s2"],row["retry_s0"],row["retry_s1"],row["retry_s2"],row["expected_retry"])
    for source in ("historical_trace","synthetic"):
        group=[r for r in rows if r["source"]==source]
        print(source,len(group),{s:sum(r["retry_"+s] is True for r in group) for s in ("s0","s1","s2")})
    print(out/"replay.csv")

if __name__=="__main__":
    main()
