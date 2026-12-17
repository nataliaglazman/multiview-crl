"""Stage 239 (rules in causal/stage239/NOTES.md: written 16 Dec 15:24, amended 15:45, 15:48 and 16:20, all before any
code ran on ADNI data): each box's shared width from its GRIDE curve across scales, and which widths that curve can
read at the boxes' noise level. The rule is the 16:20 amendment's.

    python twonn239.py calibrate CAL.json [--draws 5] [--jobs 8]                     PC: synthetic codes only
    python twonn239.py measure MEAS.json --exports DIR --bank BANK [--jobs 8]        cluster: per-box aggregates
    python twonn239.py read CAL.json MEAS.json [--out READ.json] [--summary TXT]     PC: the rules

The measure (every code, synthetic or ADNI): each view centred per unit and divided by its overall spread (the square
root of its summed unit variances) on the first N_FIT rows; m the views' mean and e half their difference over all
rows; the noise ratio r (trace of e's covariance over m's); GRIDE (Denti et al. 2022) on m at n1 in SCALES: the code's
curve.
calibrate: the references (stage 108's sine codes, twonn_calibration.codes, in four law-phase conditions, and stage
    221's tanh worlds, posthoc221_world.world, at three curvatures: seven conditions; D in DIMS, nominal ratios in
    RATIOS, DRAWS each) and the control (fresh codes of every D in both families at TARGETS, CONTROL_DRAWS per
    condition), all at the bank's sizes.
measure: per box and seed of stage 218's 160,000-step exports, the measure on the box's two 32-unit views. Aggregates
    only.
read: per box and seed, K (the D of the nearest reference curve at the box's r among all seven conditions) and its
    distance; per band, the trusted range and the fit threshold (the control read against the other family's
    references only); the boxes' calls and R239.

Decided at build (16 Dec, before any ADNI read): a band with no trusted width (width 1 already fails) makes its boxes
unmeasured ("no width trusted in the band"), not "wider than the trusted range"; ties between reference curves go to
the first condition and the smaller D; the read refuses measures whose sizes or scales differ from the calibration's.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "stage108"), str(HERE.parent / "stage107"), str(HERE.parent / "stage221")]

N, N_FIT, UNITS = 1552, 1121, 32
LAWS, SIGMAS = ("uniform", "gaussian"), (0.75, 1.5)
CURVATURES = (1.0, 2.0, 4.0)
DIMS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24)
RATIOS = (0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64)
BAND_EDGES = (0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32)
SCALES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
DRAWS = 5
CONTROL_DRAWS = 3
TRUST, MIN_PER_K = 0.8, 5
FIT_Q = 95
SEED_SPREAD = 2
MEASURED, PARTLY = 0.5, 0.1
SEEDS = (42, 1, 2)
CALLS = ("measured", "wider than the trusted range", "unmeasured")
REASONS = ("off the grid", "no reference fits", "no width trusted in the band", "seeds disagree",
           "seeds straddle the trusted range")


def conds():
    return [f"sine {law} {sigma:g}" for law in LAWS for sigma in SIGMAS] + [f"tanh {v:g}" for v in CURVATURES]


def family(cond):
    return cond.split()[0]


def other(fam):
    return "tanh" if fam == "sine" else "sine"


def rkey(r):
    return f"{r:g}"


def targets():
    mids = [float(np.sqrt(BAND_EDGES[i] * BAND_EDGES[i + 1])) for i in range(len(BAND_EDGES) - 1)]
    return sorted(set(BAND_EDGES) | set(mids))


# --- the measure ----------------------------------------------------------------------------------------------------


def gride(dist, n1):
    """GRIDE's maximum-likelihood dimension from mu = r_{2 n1} / r_{n1} over all points (dist: each point's sorted
    distances to its neighbours, itself excluded)."""
    from scipy.optimize import minimize_scalar
    from scipy.special import betaln

    n2 = 2 * n1
    lmu = np.log(np.maximum(dist[:, n2 - 1], 1e-12) / np.maximum(dist[:, n1 - 1], 1e-12))
    lmu = lmu[lmu > 0]

    def nll(d):
        a = d * lmu
        return -(len(lmu) * np.log(d) + (n2 - n1 - 1) * (a + np.log(-np.expm1(-a))).sum()
                 - ((n2 - 1) * d + 1) * lmu.sum() - len(lmu) * betaln(n2 - n1, n1))

    return float(minimize_scalar(nll, bounds=(0.05, 80), method="bounded").x)


def scale_views(x, n_fit):
    """x: (2, n, units). Each view centred per unit and divided by its overall spread, both on the first n_fit rows."""
    fit = x[:, :n_fit]
    mu = fit.mean(1, keepdims=True)
    sd = np.sqrt(((fit - mu) ** 2).sum(2).mean(1))[:, None, None]
    return (x - mu) / np.where(sd > 0, sd, 1.0)


def measure_code(x, n_fit):
    """x: (2, n, units), fitting rows first."""
    from sklearn.neighbors import NearestNeighbors

    z = scale_views(np.asarray(x, dtype=np.float64), n_fit)
    m, e = (z[0] + z[1]) / 2, (z[0] - z[1]) / 2
    dist, _ = NearestNeighbors(n_neighbors=2 * max(SCALES) + 1).fit(m).kneighbors(m)
    return {"r": float(np.trace(np.cov(e.T)) / np.trace(np.cov(m.T))), "curve": [gride(dist[:, 1:], s) for s in SCALES]}


# --- the synthetic codes --------------------------------------------------------------------------------------------


def code(cond, d, ratio, seed):
    """(2, N, UNITS), fitting rows first: a sine code (stage 108's) or a tanh world (stage 221's; its view noise sd
    set for the noise ratio, sigma^2 / 2 over 1 + sigma^2 / 2 on unit-variance features)."""
    parts = cond.split()
    if parts[0] == "sine":
        import twonn_calibration as TC

        x = TC.codes(N, [TC.SD] * d, UNITS, parts[1], float(parts[2]), ratio, np.random.default_rng(seed))
    else:
        import posthoc221_world as PW

        tr, ho = PW.world(d, float(parts[1]), float(np.sqrt(2 * ratio / (1 - ratio))), seed)
        x = np.concatenate([tr, ho], axis=1)
    if x.shape != (2, N, UNITS):
        raise SystemExit(f"{cond}: a code of shape {x.shape}, not {(2, N, UNITS)}")
    return x


def one(cond, d, ratio, seed):
    return measure_code(code(cond, d, ratio, seed), N_FIT)


def calibrate(out, draws=DRAWS, jobs=8):
    from joblib import Parallel, delayed

    cs = conds()
    tasks = [("ref", c, d, r, [239, 4, ci, ri, d, i]) for ci, c in enumerate(cs) for ri, r in enumerate(RATIOS)
             for d in DIMS for i in range(draws)]
    tasks += [("control", c, d, r, [239, 5, ci, ri, d, i]) for ci, c in enumerate(cs) for ri, r in enumerate(targets())
              for d in DIMS for i in range(CONTROL_DRAWS)]
    res = Parallel(n_jobs=jobs, backend="loky")(delayed(one)(t[1], t[2], t[3], t[4]) for t in tasks)
    refs = {c: {rkey(r): {str(d): [] for d in DIMS} for r in RATIOS} for c in cs}
    control = []
    for (role, c, d, r, seed), m in zip(tasks, res):
        if role == "ref":
            refs[c][rkey(r)][str(d)].append(m)
        else:
            control.append({"condition": c, "family": family(c), "k": d, "target_ratio": r, "draw": seed[-1], **m})
    rep = {"stage": 239, "part": "calibration", "rule": "16 Dec 16:20", "n": N, "n_fit": N_FIT, "units": UNITS,
           "dims": list(DIMS), "ratios": list(RATIOS), "scales": list(SCALES), "targets": targets(), "draws": draws,
           "control_draws": CONTROL_DRAWS, "conditions": cs, "references": refs, "control": control}
    Path(out).write_text(json.dumps(rep, indent=1) + "\n")
    return rep


# --- the mapping ----------------------------------------------------------------------------------------------------


def table(refs):
    """{condition: {D: (mean measured ratios ascending, the mean log curve at each)}} over the nominal ratios."""
    out = {}
    for c, by_r in refs.items():
        out[c] = {}
        for d in DIMS:
            pts = sorted(((float(np.mean([m["r"] for m in by_r[rkey(r)][str(d)]])),
                           np.mean([np.log(m["curve"]) for m in by_r[rkey(r)][str(d)]], axis=0)) for r in RATIOS),
                         key=lambda p: p[0])
            out[c][d] = (np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))
    return out


def curve_at(tab_cd, r):
    """One condition and D's mean log curve at measured noise ratio r (linear in log r between the two ratios that
    bracket r); None unless r is bracketed."""
    rs, curves = tab_cd
    if not rs[0] <= r <= rs[-1]:
        return None
    return np.array([np.interp(np.log(r), np.log(rs), curves[:, i]) for i in range(curves.shape[1])])


def band_of(r):
    if not np.isfinite(r) or not BAND_EDGES[0] <= r <= BAND_EDGES[-1]:
        return None
    return min(max(j for j in range(len(BAND_EDGES)) if BAND_EDGES[j] <= r), len(BAND_EDGES) - 2)


def nearest(tab, curve, r, fams=None):
    """(K, distance, condition): the nearest reference curve at r (mean squared difference of log curves) among the
    conditions of the families `fams` (all if None); None off the grid (r outside the bands, or any condition and D,
    of any family, not bracketing r)."""
    if band_of(r) is None:
        return None
    lc = np.log(np.maximum(np.asarray(curve, dtype=np.float64), 1e-12))
    at = {(c, d): curve_at(tab[c][d], r) for c in tab for d in DIMS}
    if any(v is None for v in at.values()):
        return None
    best = None
    for (c, d), ref in at.items():
        if fams is not None and family(c) not in fams:
            continue
        dist = float(np.mean((lc - ref) ** 2))
        if best is None or dist < best[1]:
            best = (d, dist, c)
    return best


def recovered(k, est):
    if est is None:
        return False
    return abs(est - k) <= 1 if k <= 8 else abs(est - k) <= 0.25 * k


def read_control(tab, control):
    """Each control code read against the other family's references only."""
    return [nearest(tab, c["curve"], c["r"], (other(c["family"]),)) for c in control]


def trust(tab, control, reads=None):
    """Per band: per family and width, the control codes there and the share recovered (each read against the other
    family's references); the trusted range (from width 1 up to the first width that, in either family, has fewer than
    MIN_PER_K codes or a share below TRUST; None if width 1 fails); the fit threshold (the FIT_Q-th percentile of
    those codes' nearest distances)."""
    reads = read_control(tab, control) if reads is None else reads
    bands = {}
    for b in range(len(BAND_EDGES) - 1):
        entry = {"from": BAND_EDGES[b], "to": BAND_EDGES[b + 1], "sine": {}, "tanh": {}}
        top, going = None, True
        for d in DIMS:
            ok = True
            for fam in ("sine", "tanh"):
                hits = [recovered(d, rd[0]) for c, rd in zip(control, reads)
                        if rd is not None and c["family"] == fam and c["k"] == d and band_of(c["r"]) == b]
                share = float(np.mean(hits)) if hits else None
                entry[fam][str(d)] = {"codes": len(hits), "share": share}
                ok = ok and len(hits) >= MIN_PER_K and share is not None and share >= TRUST
            going = going and ok
            if going:
                top = d
        dists = [rd[1] for c, rd in zip(control, reads) if rd is not None and band_of(c["r"]) == b]
        entry["trusted_up_to"] = top
        entry["fit_max"] = float(np.percentile(dists, FIT_Q)) if dists else None
        entry["control_codes"] = len(dists)
        bands[str(b)] = entry
    return bands


# --- the boxes ------------------------------------------------------------------------------------------------------


def box_call(seeds, bands):
    """seeds: per seed {"K", "distance", "band"}. Returns (call, width or None, reason)."""
    if any(s["K"] is None or s["band"] is None for s in seeds):
        return "unmeasured", None, "off the grid"
    fits = [bands[str(s["band"])]["fit_max"] for s in seeds]
    if any(f is None or s["distance"] > f for s, f in zip(seeds, fits)):
        return "unmeasured", None, "no reference fits"
    tops = [bands[str(s["band"])]["trusted_up_to"] for s in seeds]
    if any(t is None for t in tops):
        return "unmeasured", None, "no width trusted in the band"
    inside = [s["K"] <= t for s, t in zip(seeds, tops)]
    if all(inside):
        ks = [s["K"] for s in seeds]
        if max(ks) - min(ks) > SEED_SPREAD:
            return "unmeasured", None, "seeds disagree"
        return "measured", float(np.median(ks)), ""
    if not any(inside):
        return "wider than the trusted range", None, ""
    return "unmeasured", None, "seeds straddle the trusted range"


def verdict(calls):
    share = sum(c == "measured" for c in calls) / len(calls)
    word = ("per-box widths measured" if share >= MEASURED else "partly measured" if share >= PARTLY
            else "unmeasured")
    return word, share


def measure(out, exports, bank, jobs=8):
    from joblib import Parallel, delayed

    import score221 as S21

    rep = {"stage": 239, "part": "adni measures", "rule": "16 Dec 16:20", "scales": list(SCALES), "seeds": {}}
    for s in SEEDS:
        t1, fl, train, held, _ = S21.load_export(Path(exports) / f"s{s}_160k.npz", bank)
        if not (np.array_equal(train, np.arange(len(train))) and t1.shape[2] == UNITS):
            raise SystemExit(f"s{s}: the export's rows are not training then held-out, or not {UNITS} units")
        k = t1.shape[1]
        res = Parallel(n_jobs=jobs, backend="loky")(
            delayed(measure_code)(np.stack([t1[:, b], fl[:, b]]), len(train)) for b in range(k))
        rep["seeds"][str(s)] = {str(b): r for b, r in enumerate(res)}
        rep["n"], rep["n_fit"] = int(len(t1)), int(len(train))
        print(f"s{s}: {k} boxes measured; median noise ratio {np.median([r['r'] for r in res]):.3f}; median curve "
              + " ".join(f"{v:.1f}" for v in np.median([r["curve"] for r in res], axis=0)), flush=True)
    Path(out).write_text(json.dumps(rep, indent=1) + "\n")
    return rep


def read(cal_path, meas_path, out=None, summary=None):
    cal = json.loads(Path(cal_path).read_text())
    meas = json.loads(Path(meas_path).read_text())
    if (meas["n"], meas["n_fit"], meas["scales"]) != (cal["n"], cal["n_fit"], cal["scales"]) or \
            cal["scales"] != list(SCALES) or cal["dims"] != list(DIMS):
        raise SystemExit("the measures, the calibration and this script differ in sizes, scales or widths")
    tab = table(cal["references"])
    bands = trust(tab, cal["control"])
    rep = {"stage": 239, "part": "reading", "rule": "16 Dec 16:20", "scales": list(SCALES), "bands": bands}
    boxes = sorted(meas["seeds"][str(SEEDS[0])], key=int)
    per_box, calls = {}, []
    for b in boxes:
        seeds = []
        for s in SEEDS:
            m = meas["seeds"][str(s)][b]
            near = nearest(tab, m["curve"], m["r"])
            seeds.append({"seed": s, "K": near[0] if near else None, "distance": near[1] if near else None,
                          "condition": near[2] if near else None, "band": band_of(m["r"]), "r": m["r"],
                          "curve": m["curve"]})
        call, width, why = box_call(seeds, bands)
        calls.append(call)
        per_box[b] = {"call": call, "width": width, "reason": why, "seeds": seeds}
    word, share = verdict(calls)
    widths = [v["width"] for v in per_box.values() if v["width"] is not None]
    rep.update(boxes=per_box, r239=word, measured_share=share, counts={c: calls.count(c) for c in CALLS},
               reasons={w: sum(v["reason"] == w for v in per_box.values()) for w in REASONS},
               widths={"n": len(widths), "quartiles": [float(np.percentile(widths, q)) for q in (25, 50, 75)]
                       if widths else None, "counts": {f"{w:g}": widths.count(w) for w in sorted(set(widths))}})
    if out:
        Path(out).write_text(json.dumps(rep, indent=1) + "\n")
    text = summarize(rep)
    if summary:
        Path(summary).write_text(text)
    print(text, end="")
    return rep


def fmt(v, spec=".2f"):
    return "-" if v is None else v if isinstance(v, str) else format(v, spec)


def summarize(rep):
    lines = ["== Stage 239: each box's shared width from its GRIDE curve (n1 = "
             + ", ".join(str(s) for s in rep["scales"]) + "; stage 218's 160,000-step box codes, 32 units; rule 16 Dec 16:20)"]
    for b, e in rep["bands"].items():
        lines.append(f"-- band {e['from']:g}-{e['to']:g}: trusted up to width {fmt(e['trusted_up_to'], 'g')}; fit "
                     f"threshold {fmt(e['fit_max'], '.4f')}; recovered per width, sine / tanh (codes): "
                     + ", ".join(f"{d} {fmt(e['sine'][d]['share'])}/{fmt(e['tanh'][d]['share'])} "
                                 f"({e['sine'][d]['codes']}/{e['tanh'][d]['codes']})" for d in e["sine"]))
    seeds = [s for b in rep["boxes"].values() for s in b["seeds"]]
    rs = [s["r"] for s in seeds]
    lines.append(f"-- boxes' noise ratios: median {np.median(rs):.3f} [{np.percentile(rs, 5):.3f}, "
                 f"{np.percentile(rs, 95):.3f}] (5th-95th); median curve "
                 + " ".join(f"{v:.1f}" for v in np.median([s["curve"] for s in seeds], axis=0)))
    lines.append(f"-- calls: {rep['counts']}; unmeasured because: {rep['reasons']}")
    if rep["widths"]["quartiles"]:
        lines.append(f"-- measured widths: {rep['widths']['n']} boxes, quartiles "
                     + " / ".join(f"{q:.1f}" for q in rep["widths"]["quartiles"]) + f"; counts {rep['widths']['counts']}")
    for b in ("85", "214", "224"):
        if b in rep["boxes"]:
            e = rep["boxes"][b]
            lines.append(f"-- box {int(b):03d}: {e['call']} {fmt(e['width'], '.1f')} ({e['reason'] or 'ok'}); per seed K "
                         + ", ".join(fmt(s["K"], "g") for s in e["seeds"]) + "; r "
                         + ", ".join(f"{s['r']:.3f}" for s in e["seeds"]) + "; curve (s42) "
                         + " ".join(f"{v:.1f}" for v in e["seeds"][0]["curve"]))
    lines.append(f"VERDICT R239: {rep['r239']} ({rep['measured_share']:.0%} of {len(rep['boxes'])} boxes measured)")
    return "\n".join(lines) + "\n"


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("out")
    c.add_argument("--draws", type=int, default=DRAWS)
    c.add_argument("--jobs", type=int, default=8)
    m = sub.add_parser("measure")
    m.add_argument("out")
    m.add_argument("--exports", required=True)
    m.add_argument("--bank", required=True)
    m.add_argument("--jobs", type=int, default=8)
    r = sub.add_parser("read")
    r.add_argument("cal")
    r.add_argument("meas")
    r.add_argument("--out")
    r.add_argument("--summary")
    a = p.parse_args(argv)
    if a.cmd == "calibrate":
        calibrate(a.out, a.draws, a.jobs)
    elif a.cmd == "measure":
        measure(a.out, a.exports, a.bank, a.jobs)
    else:
        read(a.cal, a.meas, a.out, a.summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
