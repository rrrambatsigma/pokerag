import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from replay import ART, THRESHOLD, score

def main():
    fixture = Path(__file__).with_name("challenge.json")
    cases = json.loads(fixture.read_text())
    assert len(cases) == 32 and len({c["id"] for c in cases}) == 32
    rows = []
    for c in cases:
        s = score(c["question"], c["titles"], c["confidence"], c["passages"])
        rows.append({"id": c["id"], "expected_retry": c["expected_retry"],
                     **{f"s{i}": s[i] for i in range(3)},
                     **{f"retry_s{i}": s[i] < THRESHOLD for i in range(3)}})
    out = ART / "ref03-offline-replay-v1"
    out.mkdir(exist_ok=True)
    with (out / "challenge-results.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for i in range(3):
        print(f"S{i}", Counter((r["expected_retry"], r[f"retry_s{i}"]) for r in rows))
    for f in (fixture, Path(__file__).with_name("replay.py")):
        print(f.name, hashlib.sha256(f.read_bytes()).hexdigest())

if __name__ == "__main__":
    main()
