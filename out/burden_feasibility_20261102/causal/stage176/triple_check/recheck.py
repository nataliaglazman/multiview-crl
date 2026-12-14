"""Independent recomputation of stage 176's quoted numbers from out/score.json (no decode.py imports)."""
import json, statistics as st, math, sys
s = json.load(open(sys.argv[1]))
C, CE, V = s["cells"], s["ceiling"], ("t1", "flair")
arm = lambda a: [f"{a}_s{k}" for k in (42, 1, 2)]
print("== rules, recomputed")
for a in "CA":
    ages = [C["age"][l][v]["r"] > C["age"][l][v]["null_q95"] for l in arm(a) for v in V]
    fin = all(math.isfinite(s["decoders"][l][v]["validation_loss"]) for l in arm(a) for v in V)
    print(f"G_{a}", sum(ages), "of 6 above; finite", fin)
    for x in ("sex", "mmse", "nfl", "ptau217"):
        k = sum(C[x][l][v]["r"] > C[x][l][v]["null_q95"] for l in arm(a) for v in V)
        print(f"  V_{a}_{x}: {k} of 6")
for x in ("age", "sex", "mmse", "nfl", "ptau217"):
    parts = []
    for v in V:
        c = [C[x][l][v]["r"] for l in arm("C")]; a = [C[x][l][v]["r"] for l in arm("A")]
        d = st.median(c) - st.median(a)
        pair = st.median([ci - ai for ci in c for ai in a])
        parts.append(f"{v}: median diff {d:+.4f} (pairwise median {pair:+.4f}), C apart above {min(c) > max(a)}, A apart above {max(c) < min(a)}")
    print(f"D_{x}:", " | ".join(parts))
print("== null 95% points: age refit max", max(C["age"][l][v]["null_q95"] for a in "CA" for l in arm(a) for v in V),
      "| all refit cells min/max", min(C[x][l][v]["null_q95"] for x in C for a in "CA" for l in arm(a) for v in V),
      max(C[x][l][v]["null_q95"] for x in C for a in "CA" for l in arm(a) for v in V))
print("== r / sqrt(c) over every cell (refit and own)")
ratios = [(C[x][l][v]["r"] / math.sqrt(CE[x][v]["r"]), x, l, v) for x in C for l in C[x] for v in V]
print("  max", max(ratios)[:1], max(ratios)[1:], " min", round(min(ratios)[0], 3), min(ratios)[1:])
above_c = {x: sum(C[x][l][v]["r"] > CE[x][v]["r"] for a in "CA" for l in arm(a) for v in V) for x in C}
print("  refit cells with r > c, of 6+6:", above_c)
print("== partial R2 by arm and view (refit), and own-decoder r - refit r")
for x in C:
    row = []
    for v in V:
        for a in "CA":
            p = [C[x][l][v]["partial"]["r2"] for l in arm(a)]
            row.append(f"{v} {a} {min(p):.3f}-{max(p):.3f}")
    own = [C[x][l + "_own"][v]["r"] - C[x][l][v]["r"] for l in arm("A") for v in V]
    print(f"  {x:8s}", " | ".join(row), f"| own-refit r {min(own):+.3f}..{max(own):+.3f}")
print("== validation loss and epochs")
for l, d in s["decoders"].items():
    print(" ", l, {v: (round(d[v]["validation_loss"], 4), d[v]["epoch"], d[v]["epochs_run"], d[v]["stopped"]) for v in V}, d["gpu"])
print("== linearization, same-sample r (all cells)")
lin = [C[x][l][v]["linearization"] for x in C for l in C[x] for v in V]
print("  linearization", round(min(lin), 4), round(max(lin), 4))
for grp in (("age", "sex"), ("mmse", "nfl", "ptau217")):
    fr = [C[x][l][v]["full_r"] for x in grp for l in C[x] for v in V]
    print("  same-sample", grp, round(min(fr), 3), round(max(fr), 3))
sa = s["seed_agreement"]
for a in "CA":
    vals = [u for x in sa for v in V for u in sa[x][a][v]]
    print(f"  seed agreement {a}", round(min(vals), 3), round(max(vals), 3), "| mmse", [round(u, 3) for v in V for u in sa["mmse"][a][v]])
ov = [u for x in s["own_vs_refit"] for l in s["own_vs_refit"][x] for u in s["own_vs_refit"][x][l].values()]
print("  own vs refit maps", round(min(ov), 3), round(max(ov), 3))
print("== counts", s["counts"], {x: s["variables"][x]["n"] for x in s["variables"]}, {x: round(s["variables"][x]["change"], 4) for x in s["variables"]})
