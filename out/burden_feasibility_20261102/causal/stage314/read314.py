# Stage 314's group results against the rules' expectations, and the tables for the answer. python3 read314.py
import json
d = json.load(open("out314/result.json")); c = d["cells"]; f = lambda v: f"{v:+.3f}" if v < 0 else f"{v:.3f}"; iv = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
print("largest miss against recorded reads:", max(d["gate"].values()), "| sets:", {k: len(v) for k, v in d["sets"].items()})
W = ("T1", "FLAIR", "side", "code", "votes", "best", "code25", "code75"); S = ["average", "faint third", "middle third", "strong third", "own parts", "own parts, faint third", "mostly in FLAIR", "mostly in T1"]
S = [s for s in S if s in d["sets"]]; T = [k for k in c["R"]["best"] if k not in S and k != "all 253"]
print("\nExpected: rule 1 averaged about .30 (known: T1 .295, FLAIR .275, side .273); rule 2 .305 v .290; averaged worse than side by side for A; lesion load within .05")
for s in S + T:
    print(f"\n{s}"); [print(f"  {m:3s}", " ".join(f"{w} {f(c[m][w][s][0])}" for w in W)) for m in ("R", "A", "R1", "A2", "A1")]
print("\nPaired differences"); 
for s in S + T: print(f"  {s:26s} code-side R {iv(d['rule1'][s])} | votes-side R {iv(d['more']['R']['votes - side'][s])} | best R-A {iv(d['rule2'][s])} | mixed-control {iv(d['rule3'][s])} ({d['rule3'][s][3]}) | mixed-R best {iv(d['mixed against each model']['R'][s])} | mixed-A best {iv(d['mixed against each model']['A'][s])}")
print("\n1 mm and more people, best way against R's best way"); [print(f"  {s:26s}", " | ".join(f"{m} {iv(d['finer and more people'][m][s])}" for m in ("R1", "A2", "A1"))) for s in S + T]
print("\nuseless numbers:", {m: iv(d["useless numbers"][m]["average"]) for m in "RA"}, "| side - T1:", {m: iv(d["more"][m]["side - T1"]["average"]) for m in "RA"})
print("match (trained-on, new):", {m: [round(sum(x[i] for x in v) / len(v), 2) for i in (0, 1)] for m, v in d["match"].items()})
print("trained-on people, average:", {m: {w: round(v, 3) for w, v in d["trained_on_people"][m].items()} for m in ("R", "A", "A1")})
s = d["strength"]; own = {v: s[v]["own"] for v in ("T1", "FLAIR", "T1 by chance", "FLAIR by chance")}; n = d["names"]; top = [max(a, b) for a, b in zip(own["T1"], own["FLAIR"])]
print("\nstrength, percent of the differences between scans: faint / middle / strong third median", [round(100 * sorted(top[n.index(x)] for x in d["sets"][k])[len(d["sets"][k]) // 2], 3) for k in ("faint third", "middle third", "strong third")], "chance, 95th percentile", [round(100 * sorted(own[v])[240], 3) for v in ("T1 by chance", "FLAIR by chance")])
print("reading follows strength:", d["reading follows strength"]); print("mostly in FLAIR:", d["sets"].get("mostly in FLAIR")); print("mostly in T1:", d["sets"].get("mostly in T1")); print("faint third:", d["sets"]["faint third"])
print("\nahead by width, best way:", {w: iv(x["average"]) for w, x in d["ahead by width"].items()}); print("bias:", {k: iv(x["bias"]) for k, x in d["bias"].items()})
