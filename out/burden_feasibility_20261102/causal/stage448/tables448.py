"""Stage 448: the report's tables from back/*.json (or another folder). Never re-scores.   python tables448.py [FOLDER]"""
import json
import sys
from pathlib import Path

D = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "back")
R = {n: json.loads((D / f"{n}.json").read_text()) for n in ("whole", "result", "reading", "known", "style", "brain", "choice", "boxes") if (D / f"{n}.json").exists()}
pc = lambda x: f"{100 * x:.1f}"  # noqa: E731
sp = lambda g: f"{100 * g['gap']:+.1f} [{100 * g['low']:+.1f}, {100 * g['high']:+.1f}]"  # noqa: E731
if "result" in R:
    print("GATES", json.dumps(R["result"]["gates"], indent=0)[:2500])
t = R["whole"]["table"]
for m in ("seven", "all"):
    print(f"\n== {m}: false association left % / measure itself left % / wrong links % (patterns 30,60,120 | random numbers)")
    for k, v in t.items():
        s = v[m]
        print(f"{k:24s} {pc(s['false association left']['gap'])} [{pc(s['false association left']['low'])},{pc(s['false association left']['high'])}] {pc(s['the measure itself left'])} | {pc(s['wrong links'])} | {[pc(x) for x in s['wrong links with 30, 60, 120 patterns']]} | {[pc(x) for x in s['with as many random numbers']]}" + (f" | true {[pc(x) for x in v['true links found']]}" if m == "seven" else ""))
    print("-- gaps")
    for k, v in R["whole"]["gaps"].items():
        s = v[m]
        print(f"{k:60s} n{v['pairs']} assoc {sp(s['false association left'])} | wrong {sp(s['wrong links'])} | true16 {pc(s['true links of .16'])} | {s['word']} | 30: {sp(s['wrong links, 30 patterns'])} 60: {sp(s['wrong links, 60 patterns'])} 120: {sp(s['wrong links, 120 patterns'])}")
if "style" in R:
    print("\n== style", R["style"]["words"])
    for k, v in R["style"]["models"].items():
        print(k, v["one-scan part, age and sex beside"], "| others beside:", v["one-scan part, the other 14 parcels beside too"]["value"])
    for k, v in R["style"]["gaps"].items():
        if "age and sex" in k:
            print(k, sp(v), v["word"])
if "reading" in R:
    print("\n== reading", json.dumps(R["reading"], indent=0))
if "known" in R:
    print("\n== parcels", R["choice"])
    for k, v in R["known"].items():
        print(k, {q: (x["measures"]["a right parcel"], x["measures"]["only others"]) for q, x in v["share held"].items()}, "none:", v["no cause"]["false links per link"])
