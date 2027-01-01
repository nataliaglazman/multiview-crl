"""Tables for NOTES.md from the saved answer; nothing is worked out again.   python3 tables504.py back/answer.json"""
import json
import sys

x = json.load(open(sys.argv[1]))
v, at, w = x["values"], x["same agreement"], x["words"]
READ, OTHER, SEEDS = "read|both kinds", "other|both kinds", (42, 1, 2)
near = lambda q: f"{q:.3f}".replace("0.", ".", 1)
sign = lambda q: f"{q:+.3f}".replace("0.", ".", 1)
gap = lambda d: "does not get there" if d is None else f"{sign(d[0])} [{near(d[1])}, {near(d[2])}]"
mean = lambda k, q: sum(v[k.format(s)][q] for s in SEEDS) / 3
NAME = {"M": "M, new network, 1 mm", "N": "N, new network, 2 mm", "MP": "**M+P**", "MM": "M+M'", "MC": "M+C", "MW": "M+W"}
print("| | agreement | reading | the other scan type's reader | ADNI: agreement | reading | the other scan type's reader |\n|---|---|---|---|---|---|---|")
for k, n in NAME.items():
    far = [near(mean(f"{k}{{}}_0", q)) for q in ("agree", READ, OTHER)]
    here = [near(mean(f"ADNI|{k}{{}}|0", q)) for q in ("agree", READ, OTHER)] if f"ADNI|{k}42|0" in v else ["see above"] * 3
    print(f"| {n} | " + " | ".join(far + here) + " |")
print(f"| finished system, M+P, {x['trips']} trips | " + " | ".join(near(mean("MP{}_fixed", q)) for q in ("agree", READ, OTHER)) + " | | | |")
print("\n| at the same agreement | usual reader | the other scan type's reader | word |\n|---|---|---|---|")
for q, n in {"1": "1. M+P minus M+M', four studies", "1, ADNI": "1. the same, ADNI's 272", "2a": "2a. M+P minus M+C, four studies", "2a, ADNI": "2a. ADNI", "2b": "2b. M+P minus M+W, four studies", "2b, ADNI": "2b. ADNI"}.items():
    print(f"| {n} | {gap(at[q] and at[q][READ])} | {gap(at[q] and at[q][OTHER])} | **{w[q]}** |")
f = x["finished"]
print(f"| 3. finished systems, 1 mm minus 2 mm, as they are | {gap(f[READ])} | {gap(f[OTHER])} | **{w['3']}**; agreement {gap(f['agree'])}, **{w['3, agreement']}** |")
print(f"| 4. M minus N, four studies | {gap(at['4'] and at['4'][READ])} | {gap(at['4'] and at['4'][OTHER])} | **{w['4']}** |")
for q in [k for k in at if k not in ("1", "1, ADNI", "2a", "2a, ADNI", "2b", "2b, ADNI", "4")]:
    print(f"| described: {q} | {gap(at[q] and at[q][READ])} | {gap(at[q] and at[q][OTHER])} | |")
less, blur = x["smaller beside M"], x["blurred beside N"]
print(f"\nhow much smaller the regions' gain is beside M than beside N: {gap(less and less[READ])}, the other scan type's reader {gap(less and less[OTHER])}")
print("blurred regions beside N (N+B minus N+P): " + ("does not get there" if blur is None else "; ".join(f"{k} {gap(d)}" for k, d in blur.items() if k != "trips needed")))
print("M minus N on ADNI, as they are, by kind of measure:")
for k, d in x["M minus N on ADNI by kind"].items():
    print(f"- {k}: {gap(d)} ({', '.join(sign(c) for c in d[3])})")
print("M minus N, four studies, at the same agreement, by group:")
for k, d in (at["4"] or {}).items():
    if k != "trips needed":
        print(f"- {k}: {gap(d)}")
print("\nwords:", w)
