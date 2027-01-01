"""Stage 327, looked at after the verdict (described only; NOTES.md, "Read"), from score327.py's totals:   python after327.py > after.txt
  1 what share of the loss of what changes is extra    2 the same at equal steps, and the change slope C    3 does it rest on a few regions
  4 three measures of C: how much less F reads them between people, beside how much less it follows their change"""
import csv
import json
import re

import numpy as np

import codes327 as C
import curves327 as Q
import rules327 as R

z, g = np.load("out/reads.npz"), json.load(open("out/gates.json"))
table = {r["measure"]: r for r in csv.DictReader(open("rates.csv"))}
names = [str(m) for m in z["measures"]]
group, kinds = (np.array([table[m][k] for m in names]) for k in ("group", "family"))
lost = np.array([float(table[m]["does_not_last"]) for m in names])
span = lost[group == "changing"].mean() - lost[group == "lasting"].mean()
at = {str(j): i for i, j in enumerate(z["jobs"])}
r2 = np.array([[z["r2"][[at[f"{a}_{s}_{k}"] for k in C.STEPS]] for s in C.SEEDS] for a in C.ARMS]).astype(float)  # arm seed step draw measure
stops = [[C.STEPS.index(g["stops"][f"{a}_s{s}"]) for s in C.SEEDS] for a in C.ARMS]
end = [[Q.near(r2[a, i], stops[a][i]) for i in range(3)] for a in range(2)]
n, K, L = 3, group == "changing", group == "lasting"
show = lambda d: f"{d['point']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"
extra = lambda x, who=slice(None): lambda a, i, b, j: Q.matched(x[b][j][:, who], x[a][i][:, who], lost[who], kinds[who], span)
fall = lambda x, who: lambda a, i, b, j: (x[b][j] - x[a][i])[:, who].mean(1)
rest = lambda x: lambda a, i, b, j: fall(x, K)(a, i, b, j) - extra(x)(a, i, b, j)  # what a lasting measure of the same kind and strength loses

b, k = Q.compare(extra(end), n, stops), Q.compare(fall(end, K), n, stops)
d = [[(extra(end)(0, i, 1, i), fall(end, K)(0, i, 1, i)) for i in range(n)]]
top, bottom = (np.mean([p[q] for p in d[0]], 0) for q in range(2))
print(f"1 what changes loses {show(k)}; the extra part {show(b)}; share {top[0] / bottom[0]:.2f}, over resampled people {np.percentile(top[1:] / bottom[1:], 2.5):.2f} to {np.percentile(top[1:] / bottom[1:], 97.5):.2f}, "
      f"per seed {', '.join(f'{p[0][0] / p[1][0]:.2f}' for p in d[0])}; upper end {b['lo'] / k['point']:.2f}")
print(f"  the rest, lost by what lasts too (same kind and strength) {show(Q.compare(rest(end), n, stops))}")

x_all, _ = R.curves(z["reads"], z["jobs"], z["quantities"])
print("2 at equal steps, F minus S (steps averaged in fours):  what lasts | what changes | of it extra | and the rest | change slope C, S and F, everyone")
for t in range(0, len(C.STEPS), 4):
    x = [[r2[a, i, t : t + 4].mean(0) for i in range(n)] for a in range(2)]
    print(f"   {C.STEPS[t]:5d} to {C.STEPS[t + 3]:5d}: {show(Q.compare(fall(x, L), n, stops))} | {show(Q.compare(fall(x, K), n, stops))} | {show(Q.compare(extra(x), n, stops))} | {show(Q.compare(rest(x), n, stops))} | "
          f"{x_all['C, everyone'][0, :, t : t + 4, 0].mean():.3f} {x_all['C, everyone'][1, :, t : t + 4, 0].mean():.3f}")
for who in ("L", "K", "C, everyone", "C, new people"):
    v = x_all[who]
    gain = v[:, :, -4:].mean(2) - v[:, :, :4].mean(2)  # arm, seed, draw: the last four checkpoints less the first four
    runs = np.sqrt(np.mean([(gain[a, i, 0] - gain[a, j, 0]) ** 2 / 2 for a in range(2) for i in range(n) for j in range(n) if i != j]))
    say = [f"{m[0]:+.3f} [{m[0] - h:+.3f}, {m[0] + h:+.3f}]" for m in gain.mean(1) for h in [2 * np.sqrt(m[1:].std() ** 2 + runs**2 / n)]]
    print(f"   gained from steps 250-1000 to 5250-6000, {who}: S {say[0]}, F {say[1]}; F minus S {show(Q.compare(lambda a, i, b, j: gain[b, j] - gain[a, i], n, stops))}")

region = np.array([re.sub(r"(left|right|lh|rh|volume|vol|area|thickness|surfarea|thickavg|grayvol|std|_|-|\W)", "", re.sub(r"^(ST\d+)(SV|CV|SA|TA|TS|CB)$", r"\1", m), flags=re.I).lower() for m in names])
f, s = (np.mean([end[a][i][0] for i in range(n)], 0) for a in (1, 0))
one = lambda who: float(Q.matched(f[None, who], s[None, who], lost[who], kinds[who], span)[0])
print(f"3 {len(names)} measures, {len(set(region))} regions by name (first: {names[:4]})")
rng, own = np.random.default_rng(327), [np.flatnonzero(region == r) for r in sorted(set(region))]
draws = np.array([one(np.concatenate([own[j] for j in rng.integers(0, len(own), len(own))])) for _ in range(2000)])
print(f"   resampling regions: {one(slice(None)):+.4f}, 95% {np.percentile(draws, 2.5):+.4f} to {np.percentile(draws, 97.5):+.4f}, at or above 0 in {np.mean(draws >= 0):.1%}")
gone = {str(r): one(region != r) for r in sorted(set(region))}
print(f"   leaving out one region at a time: {min(gone.values()):+.4f} to {max(gone.values()):+.4f}")
for q in (10, 20):
    who = np.argsort(np.argsort(-lost)) >= q
    print(f"   without the {q} measures that change most: {one(who):+.4f}")
print("4 between people (R2), S and F, beside the change slope (new and old people), S and F")
for name, codes in (("ventricle", ("ST37SV", "ST96SV")), ("hippocampus", ("ST29SV", "ST88SV")), ("wmh", ("ST128SV",))):
    who = np.isin(names, codes)
    c = [np.mean([Q.near(x_all[f"C {name}, everyone"][a, i, :, 0], stops[a][i]) for i in range(n)]) for a in range(2)]
    print(f"   {name}: {s[who].mean():.3f} {f[who].mean():.3f} ({f[who].mean() / s[who].mean() - 1:+.1%}, {show(Q.compare(fall(end, who), n, stops))}); slope {c[0]:.3f} {c[1]:.3f} ({c[1] / c[0] - 1:+.1%})")
