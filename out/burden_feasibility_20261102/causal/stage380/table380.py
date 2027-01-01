"""Stage 380: the paper's table, in Markdown, from result.json (group results only).   python table380.py RESULT.json"""
import json
import sys

d = json.loads(open(sys.argv[1]).read())
g = "families alike"
f = lambda x, n=3: (f"{x:.{n}f}").replace("0.", ".", 1) if abs(x) < 1 else f"{x:.{n}f}"
iv = lambda v: f"{f(v[0])} [{f(v[1])}, {f(v[2])}]"
sg = lambda v: ("+" if v[0] >= 0 else "−") + iv([abs(v[0]), v[1], v[2]])
rows = [("Our best code", "our code"), ("The other measures (A)", "list A"), ("The other measures and our code (A)", "list A + our code"), ("The other measures and 512 patterns (A)", "list A + 512 patterns"),
        ("The other measures (B)", "list B"), ("The other measures and our code (B)", "list B + our code"), ("The other measures and 512 patterns (B)", "list B + 512 patterns"), ("All measures, the missing one too", "the whole list, the measure too")]
print("| Adjusted for | Bias left, gentler | Bias left, usual | Reading, R² | Varies by (one study) |\n|---|---|---|---|---|")
print(f"| Nothing | {f(d['nothing adjusted'][g])} | {f(d['nothing adjusted'][g])} | | |")
for t, k in rows:
    v = {y: d["values"][f"{k}; {y}; {g}"] for y in ("bias", "usual", "reading", "spread")}
    print(f"| {t} | {iv(v['bias'])} | {iv(v['usual'])} | {f(v['reading'][0])} | {f(v['spread'])} |")
print("\nGaps (above 0: the first leaves less); measures of 245 where it does")
for k, n in d["wins"].items():
    print(f"- {k}: gentler {sg(d['answers'][f'{k}; bias; {g}'])}, usual {sg(d['answers'][f'{k}; usual; {g}'])}; {n} of 245")
print("\nWords:", json.dumps(d["words"], indent=0))
one = ("hippocampus volume, left and right", "lesion load", "of the 84", "of the other 169", "volumes inside the brain", "cortical area", "cortical volume", "cortical thickness")
print("\n| Gentler | nothing | code | list A | A + code | list B | B + code |\n|---|---|---|---|---|---|---|")
for s in one:
    print(f"| {s} | {f(d['nothing adjusted'][s])} | " + " | ".join(f(d["values"][f"{k}; bias; {s}"][0]) for k in ("our code", "list A", "list A + our code", "list B", "list B + our code")) + " |")
print("\nContrastive against 512 patterns, 253 measures")
for k, v in d["patterns"].items():
    if k.endswith("253, families alike"):
        print(f"- {k}: gap {sg(v['gap'])}; contrastive {iv(v['contrastive'])}; patterns {iv(v['patterns'])}")
print("\nRule, mean error:", {k: round(v, 3) for k, v in d["rule"].items()})
