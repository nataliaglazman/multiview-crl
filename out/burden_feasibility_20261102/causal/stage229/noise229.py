"""Stage 229's noise checks on simulated stand-ins (no ADNI data), run before the rules.

Stand-ins are linear Gaussian models on stage 225's own skeletons (aggregates kept on the PC), oriented as in stage
226's noise check, but with the collinearity stage 226 found on ADNI: every box is .75-.90 explained by its parents
(stage 226's stand-in used .3-.6 and overstated PC's power four-fold), every other node .5-.8.

Part A (730 subjects, stage 225's 70% graph): box 214 joins as .75 x box 224 + its own part (stage 226: |r| .74-.76).
The two cognitive children of box 224 in stage 225 (ADAS-13, FAQ) are caused by box 224 (world "224"), by box 214
("214"), or by both ("both"), at strengths matched so box 224's own share is the same in every world. Reported: how
often each box is adjacent to any cognitive score in the full sample and in 80% subsamples.

Part B (303 subjects, stage 225 A1's 40% graph): the biomarkers follow the known order (APOE4 -> Abeta42/40 -> pTau217
-> tau PET meta-temporal -> entorhinal; pTau217 -> GFAP and NfL; age -> GFAP and NfL; GFAP -> NfL). Reported: how often
PC finds each biomarker edge and each arrow, the backwards ones included, in the full sample and in 80% subsamples, and
how often a planted outcome caused by a biomarker is found.

    python noise229.py OUT.json [--jobs 6] [--resamples 40]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage226"), str(HERE.parent / "stage225")]
import noise226 as N  # noqa: E402
import score226 as S  # noqa: E402

REF70 = HERE.parent / "stage225" / "run" / "score.json"
REF40 = HERE.parent / "stage225" / "run_a1" / "score_cov40.json"
BIO = ("ptau217", "ab42_40", "nfl", "gfap", "tau_meta_temporal", "tau_entorhinal")
CASCADE = {"ab42_40": {"apoe4": -0.35}, "ptau217": {"ab42_40": -0.55}, "tau_meta_temporal": {"ptau217": 0.5},
           "tau_entorhinal": {"tau_meta_temporal": 0.9}, "gfap": {"ptau217": 0.35, "age": 0.25},
           "nfl": {"ptau217": 0.25, "age": 0.45, "gfap": 0.2}}


def topo_order(parents, names):
    order, done = [], set()
    while len(order) < len(names):
        for n in names:
            if n not in done and parents[n] <= done:
                order.append(n)
                done.add(n)
    return order


def generate(names, parents, n, rng, fixed, box_r2=(0.75, 0.9), other_r2=(0.5, 0.8)):
    """Each node from its free parents (random weights, the drawn R2) plus its fixed links (standardized weight), then
    standardized; male and APOE4 drawn as in stage 226's stand-in."""
    x = {}
    for v in topo_order(parents, names):
        if v == "male":
            x[v] = (rng.random(n) < 0.45).astype(float)
            continue
        if v == "apoe4":
            x[v] = rng.choice([0.0, 1.0, 2.0], n, p=[0.52, 0.37, 0.11])
            continue
        fx = fixed.get(v, {})
        free = sorted(q for q in parents[v] if q not in fx)
        y = np.zeros(n)
        left = 1.0
        if free:
            lo, hi = box_r2 if S.is_box(v) else other_r2
            r2 = rng.uniform(lo, hi) - sum(w * w for w in fx.values())
            r2 = max(r2, 0.1)
            w = rng.uniform(0.5, 1.0, len(free)) * rng.choice([-1, 1], len(free))
            y = np.sqrt(r2) * S.standardize(np.column_stack([S.standardize(x[q]) for q in free]) @ w)
            left -= r2
        for q, w in fx.items():
            y = y + w * S.standardize(x[q])
            left -= w * w
        x[v] = S.standardize(y + np.sqrt(max(left, 0.05)) * rng.standard_normal(n))
    return np.column_stack([x[v] for v in names])


def skeleton(ref_path, seed="42"):
    ref = json.loads(Path(ref_path).read_text())
    boxes = sorted(int(b) for b in ref["selection"]["stability"])
    names = [S.box_name(b) for b in boxes] + list(ref["clinical"]["kept"])
    parents, _ = N.dag(ref["graphs"][seed]["edges"], names)
    return names, parents


def cognition_adjacent(adj, box):
    return any(box in e and any(S.S225.tier_of(m) == 2 for m in e - {box}) for e in adj)


def sub_adj(data, names, key, frac=S.SUBSAMPLE):
    rng = np.random.default_rng(key)
    idx = np.sort(rng.choice(len(data), int(round(frac * len(data))), replace=False))
    return S.run_pc(data[idx], names)


# --- part A -----------------------------------------------------------------------------------------------------------


def world_a(cause, link, seed, n=730):
    names, parents = skeleton(REF70)
    names = names[:names.index("box224") + 1] + ["box214"] + names[names.index("box224") + 1:]
    parents["box214"] = {"box224"}
    for c in ("adas13", "faq"):
        parents[c].discard("box224")
    fixed = {"box214": {"box224": 0.75}}
    for c in ("adas13", "faq"):
        if cause == "224":
            w = {"box224": np.sqrt(link)}
        elif cause == "214":
            w = {"box214": np.sqrt(min(link / 0.5625, 0.5))}
        else:  # both, equal weights, box 224's total share kept at `link`
            k = np.sqrt(link / 0.875) / np.sqrt(3.5)
            w = {"box224": k, "box214": k}
        fixed[c] = w
        parents[c] |= set(w)
    rng = np.random.default_rng([229, seed, int(link * 1000), {"224": 1, "214": 2, "both": 3}[cause]])
    return generate(names, parents, n, rng, fixed), names


def part_a(jobs, resamples):
    from joblib import Parallel, delayed

    rows = []
    for cause in ("224", "214", "both"):
        for link in (0.10, 0.15):
            for wseed in (0, 1):
                data, names = world_a(cause, link, wseed)
                full, _ = S.run_pc(data, names)
                subs = Parallel(n_jobs=jobs, backend="loky")(
                    delayed(sub_adj)(data, names, [229, 1, wseed, int(link * 1000), r]) for r in range(resamples))
                f = {b: float(np.mean([cognition_adjacent(a, b) for a, _ in subs])) for b in ("box224", "box214")}
                row = {"cause": cause, "link": link, "world": wseed,
                       "full": {b: cognition_adjacent(full, b) for b in ("box224", "box214")}, "freq": f,
                       "d": f["box224"] - f["box214"]}
                rows.append(row)
                print(f"A cause {cause:4s} link {link:.2f} world {wseed}: full 224 {row['full']['box224']!s:5s} "
                      f"214 {row['full']['box214']!s:5s}; subsamples 224 {f['box224']:.2f} 214 {f['box214']:.2f} "
                      f"(d {row['d']:+.2f})", flush=True)
    return rows


def in_curve(jobs):
    """Is the stand-in as hard as ADNI? Planted outcomes from 16 graph boxes, part A's world (cause 224, link .10)."""
    from joblib import Parallel, delayed

    data, names = world_a("224", 0.10, 0)
    t0 = [names.index(c) for c in ("age", "male", "apoe4")]
    boxes = [n for n in names if S.is_box(n) and n != "box214"][::2]
    out = {}
    for st in (0.04, 0.08, 0.16):
        res = Parallel(n_jobs=jobs, backend="loky")(
            delayed(S.planted_run)(data, names, data[:, names.index(b)], st, [229, 2, i, int(st * 1000)], t0)
            for i, b in enumerate(boxes))
        out[st] = float(np.mean([b in nb for b, (nb, _) in zip(boxes, res)]))
        print(f"A in-curve {st:.2f}: found {out[st]:.2f} of {len(boxes)} (ADNI stage 226: .04 .30, .08 .69, .16 .98)",
              flush=True)
    return out


# --- part B -----------------------------------------------------------------------------------------------------------


def world_b(seed, n=303):
    names, parents = skeleton(REF40)
    for v in names:  # the biomarkers' own edges replaced by the known order; no biomarker causes a box or a score
        parents[v] -= set(BIO)
    for v in BIO:
        parents[v] = set(CASCADE[v])
    rng = np.random.default_rng([229, 3, seed])
    return generate(names, parents, n, rng, CASCADE), names


def bio_edges(edges):
    out = {}
    for a, m, b in edges:
        if a in BIO or b in BIO:
            if m == "<-":
                a, m, b = b, "->", a
            key = f"{a} {m} {b}" if m == "->" else " -- ".join(sorted((a, b)))
            out[" ".join(sorted((a, b)))] = key
    return out


def part_b(jobs, resamples):
    from joblib import Parallel, delayed

    rows = []
    for wseed in (0, 1):
        data, names = world_b(wseed)
        _, full = S.run_pc(data, names)
        subs = Parallel(n_jobs=jobs, backend="loky")(
            delayed(sub_adj)(data, names, [229, 4, wseed, r]) for r in range(resamples))
        edge_f, arrow_f = {}, {}
        for _, e in subs:
            for pair, key in bio_edges(e).items():
                edge_f[pair] = edge_f.get(pair, 0) + 1 / resamples
                arrow_f[key] = arrow_f.get(key, 0) + 1 / resamples
        row = {"world": wseed, "full": sorted(bio_edges(full).values()),
               "edges": {k: round(v, 2) for k, v in sorted(edge_f.items(), key=lambda kv: -kv[1])},
               "arrows": {k: round(v, 2) for k, v in sorted(arrow_f.items(), key=lambda kv: -kv[1])}}
        rows.append(row)
        print(f"B world {wseed}: full sample {row['full']}", flush=True)
        print(f"   edges in subsamples: {row['edges']}", flush=True)
        print(f"   arrows in subsamples: {row['arrows']}", flush=True)
    data, names = world_b(0)
    t0 = [names.index(c) for c in ("age", "male", "apoe4")]
    curve = {}
    for st in (0.08, 0.16, 0.32):
        res = Parallel(n_jobs=jobs, backend="loky")(
            delayed(S.planted_run)(data, names, data[:, names.index(b)], st, [229, 5, i, r, int(st * 1000)], t0)
            for i, b in enumerate(BIO) for r in range(3))
        hits = [b in nb for (b, _), (nb, _) in zip([(b, r) for b in BIO for r in range(3)], res)]
        curve[st] = float(np.mean(hits))
        print(f"B planted from a biomarker, {st:.2f}: found {curve[st]:.2f} of {len(hits)}", flush=True)
    return rows, curve


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--resamples", type=int, default=40)
    p.add_argument("--part", choices=("a", "b", "both"), default="both")
    a = p.parse_args(argv)
    t = time.time()
    rep = {}
    if a.part in ("a", "both"):
        rep["in_curve"] = in_curve(a.jobs)
        rep["a"] = part_a(a.jobs, a.resamples)
    if a.part in ("b", "both"):
        rep["b"], rep["b_curve"] = part_b(a.jobs, a.resamples)
    rep["seconds"] = round(time.time() - t)
    Path(a.out).write_text(json.dumps(rep, indent=1, default=str) + "\n")
    print(f"done in {rep['seconds']} s")


if __name__ == "__main__":
    main()
