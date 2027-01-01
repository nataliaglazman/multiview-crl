"""Stage 347 A's reading (rules in NOTES.md, written before any score). Writes summary.txt and result_a.json.
  python summary347.py STAGE_DIR
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

VIEWS, DRAWS = ("T1", "FLAIR"), 10_000
S = Path(sys.argv[1])
C = S.parent
P = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_"
load = lambda p: json.loads(Path(p).read_text())
new = {k: load(S / f"tabular_{k}.json") for k in ("rbf", "linear", "rbfdecoder")}
old = {k: load(C / "stage99" / f"tabular_{k}.json") for k in new}
hold = load(S / "a.json")
labels = [k[:-5] for k in new["rbf"]["summary"] if k.endswith(" / T1")]
width = {x: new["rbf"]["arms"][f"{x} / T1"]["width"] for x in labels}
lines = []
say = lambda x="": (lines.append(x), print(x))

# --- gates
gap, shared = {}, [x for x in labels if f"{x} / T1" in old["rbf"]["summary"]]
for k in new:
    keys = ("bias",) if k != "rbfdecoder" else ("bias", "image_tabular_f1", "skeleton_f1")
    gap[k] = max(abs(new[k]["summary"][f"{x} / {v}"][m] - old[k]["summary"][f"{x} / {v}"][m]) for x in shared for v in VIEWS for m in keys)
a1 = max(gap.values()) <= 1e-4 and len(shared) == 46 and new["rbf"]["identity"] == old["rbf"]["identity"]
say(f"Gate A1: {len(shared)} codes that stage 99 scored, largest difference " + ", ".join(f"{k} {v:.1e}" for k, v in gap.items()) + (": PASSES" if a1 else ": FAILS, nothing is read"))
code, path = {}, {x: new["rbf"]["arms"][f"{x} / T1"]["path"] for x in labels}
root = C.parents[2]
for x in labels:
    with np.load(root / path[x]) as d:
        code[x] = np.stack([d["emb_view1"], d["emb_view2"]])
a2, twins, others = True, [], []
for x in labels:
    if x.startswith("t"):
        w, s = re.fullmatch(r"t(\d+)_s(\d+)", x).groups()
        with np.load(C / "stage89/pool74" / f"{P}c{w}_20k{'' if s == '42' else '_s' + s}.npz") as d:
            a2 &= bool(np.array_equal(d["code_test"], code[x]))
        twin = C / f"{P}c{w}_20k{'' if s == '42' else '_s' + s}.npz"
        if twin.exists():
            with np.load(twin) as d:
                far = float(np.abs(np.stack([d["emb_view1"], d["emb_view2"]]) - code[x]).max() / code[x].std())
            (twins if far < 1e-3 else others).append(f"{x} ({far:.1e} SD)")
same = [(x, y) for i, x in enumerate(labels) for y in labels[i + 1:] if code[x].shape == code[y].shape and np.allclose(code[x], code[y], atol=1e-3)]
say(f"Gate A2: converted codes equal the pool files: {'PASSES' if a2 else 'FAILS'}. Same-named files in causal/: the same run {twins or 'none'}; another run {others or 'none'}")
say(f"The same code twice in the list: {same or 'none'}")
drop = {y for _, y in same}
use = [x for x in labels if x not in drop]

# --- groups
at = lambda *w: [x for x in use if width[x] in w]
table = {(k, m): np.array([[[r["effects"][f"{x} / {v}"]["error"] for r in new[k]["runs"]] for v in VIEWS] for x in use]) for k, m in (("rbf", "bias"), ("linear", "bias"))}
f1 = lambda r, x, v, m: r["discovery"][f"{x} / {v}"]["f1"] if m == "skeleton_f1" else r["discovery"][f"{x} / {v}"]["edge_groups"]["image_tabular"]["f1"]
table.update({("rbfdecoder", m): np.array([[[f1(r, x, v, m) for r in new["rbfdecoder"]["runs"]] for v in VIEWS] for x in use]) for m in ("image_tabular_f1", "skeleton_f1")})
where = {x: i for i, x in enumerate(use)}


def boot(m, g, ref=None):
    """[point, low, high] per view of a group's mean, or of its difference from ref: codes and tasks resampled (the same tasks for both)."""
    t, rng = table[m], np.random.default_rng(347)
    a = t[[where[x] for x in g]]
    b = None if ref is None else t[[where[x] for x in ref]]
    n = a.shape[2]
    task = np.stack([np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(DRAWS)]) / n  # (draws, tasks)
    def draws(x):
        c = np.stack([np.bincount(rng.integers(len(x), size=len(x)), minlength=len(x)) for _ in range(DRAWS)]) / len(x)
        return np.einsum("dc,cvt,dt->dv", c, x, task, optimize=True)
    point, d = a.mean((0, 2)), draws(a)
    if b is not None:
        point, d = point - b.mean((0, 2)), d - draws(b)
    lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
    return [[float(point[i]), float(lo[i]), float(hi[i])] for i in (0, 1)]


def word(rule, d):
    x = [v[0] for v in d]
    if min(x) >= 0.02:
        return "COSTS"
    if rule == "W":
        return "NO COST" if max(map(abs, x)) < 0.02 else "UNRESOLVED"
    return "NO COST" if max(x) < 0.01 else "UNRESOLVED"


f = lambda v: " / ".join(f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]" for x in v)
s = lambda v: " / ".join(f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]" for x in v)
out = {"gates": {"A1": a1, "A1 gaps": gap, "A2": a2, "same run": twins, "another run": others, "twice": same}, "widths": {}, "rules": {}, "one sweep (stage 74)": {}, "split": {}, "codes": {}}
assert a1 and a2, "a gate failed"
ref = at(10)
say(f"\nRULES (rbf learner; bias of the group, of the {len(ref)} pooled 10-unit codes, the difference; T1 / FLAIR; 95% over codes and tasks)")
say(f"  10 units, {len(ref)} codes: {f(boot(('rbf', 'bias'), ref))}")
for rule, name, g in (("W", "16, 24, 32 units", at(16, 24, 32)), *(("N", f"{w} units", at(w)) for w in (4, 5, 6, 7)), ("M", "8 units", at(8))):
    d = boot(("rbf", "bias"), g, ref)
    out["rules"][f"{rule}: {name}"] = {"codes": len(g), "bias": boot(("rbf", "bias"), g), "difference": d, "word": word(rule, d)}
    say(f"  Rule {rule}, {name:16s} {len(g):2d} codes: {f(out['rules'][f'{rule}: {name}']['bias'])}; {s(d)}: {word(rule, d)}")
say("\nEVERY WIDTH, all codes, T1 / FLAIR. bias, rbf learner; bias, linear learner; image-tabular F1; skeleton F1; codes that hold all 7 own parts (kernel)")
for w in sorted(set(width.values())):
    g = at(w)
    row = {"codes": len(g), **{f"{k} {m}": boot((k, m), g) for k, m in table}, "complete": sum(hold[x]["holds_kernel"] for x in g),
           "difference from 10 units": {f"{k} {m}": boot((k, m), g, ref) for k, m in table} if w != 10 else None}
    out["widths"][w] = row
    say(f"  {w:2d} units, {len(g):2d} codes: " + "; ".join(f(row[f"{k} {m}"]) for k, m in table) + f"; {row['complete']} of {len(g)}")
base = new["rbf"]["summary"], new["linear"]["summary"], new["rbfdecoder"]["summary"]
for x in ("unadjusted", "tabular", "oracle factors"):
    dd = base[2][x]
    out["widths"][x] = {"rbf bias": base[0][x]["bias"], "linear bias": base[1][x]["bias"], "image_tabular_f1": dd.get("image_tabular_f1"), "skeleton_f1": dd.get("skeleton_f1")}
    say(f"  {x}: bias {base[0][x]['bias']:.3f} (rbf), {base[1][x]['bias']:.3f} (linear)" + (f"; image-tabular F1 {dd['image_tabular_f1']:.3f}, skeleton F1 {dd['skeleton_f1']:.3f}" if "skeleton_f1" in dd else ""))
say("\nDescribed: stage 74's sweep alone (3 seeds a width, one machine): rbf bias, and against its own three 10-unit codes")
sweep = lambda w: [x for x in at(w) if x[0] in "to"]
for w in (4, 5, 6, 7, 8, 9, 10, 12, 16):
    g = sweep(w)
    out["one sweep (stage 74)"][w] = {"codes": len(g), "bias": boot(("rbf", "bias"), g), "difference": boot(("rbf", "bias"), g, sweep(10))}
    say(f"  {w:2d} units, {len(g)} codes: {f(out['one sweep (stage 74)'][w]['bias'])}; {s(out['one sweep (stage 74)'][w]['difference'])}")
say("\nDescribed: complete and incomplete codes apart (stage 96's kernel readout): rbf bias; image-tabular F1; skeleton F1")
for w in sorted(set(width.values())):
    for k, t in ((True, "complete"), (False, "incomplete")):
        g = [x for x in at(w) if hold[x]["holds_kernel"] is k]
        if g:
            out["split"][f"{w} {t}"] = {"codes": len(g), **{f"{a} {m}": boot((a, m), g) for a, m in table if a != "linear"}}
            say(f"  {w:2d} units, {t:10s} {len(g):2d}: " + "; ".join(f(v) for n, v in out["split"][f"{w} {t}"].items() if n != "codes"))
say("\nEach code: rbf bias T1 / FLAIR; weakest own-part direction (kernel) T1 / FLAIR; complete")
for x in sorted(use, key=lambda x: (width[x], x)):
    b, k = table["rbf", "bias"][where[x]].mean(1), [hold[x][v]["kernel"][0] for v in VIEWS]
    out["codes"][x] = {"units": width[x], "bias": b.tolist(), "last": k, "complete": hold[x]["holds_kernel"], "readout R2 (rbf decoder)": {v: new["rbfdecoder"]["readout_r2"][f"{x} / {v}"] for v in VIEWS}}
    say(f"  {width[x]:2d} {x:8s} {b[0]:.3f} / {b[1]:.3f}; {k[0]:+.2f} / {k[1]:+.2f}; {'yes' if hold[x]['holds_kernel'] else 'no'}")
(S / "result_a.json").write_text(json.dumps(out, indent=1))
(S / "summary.txt").write_text("\n".join(lines) + "\n")
