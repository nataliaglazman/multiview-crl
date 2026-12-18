"""Stage 261's noise check (rules in causal/stage261/NOTES.md, written 18 Dec 12:18 before this code): made-up boxes on
the PC, before any ADNI read. It sets each rule's margin m.

Worlds: 1,121 fitting and 431 held-out people, 8 boxes. In a box T1 and FLAIR share k latents; each scan has 8 latents
of its own and noise. A scan's 512 voxels are its latents through a linear map plus a tanh layer, its own random weights,
with its own latents and its noise scaled by t. k = 4, 8, 16. For each k, t is set by bisection so that W's P(own 64
components), averaged over both sides of two calibration boxes, is .2, .4 or .6: 9 settings, two draws each, 18 worlds.

Representations, 32 units like the codes: the box's k shared latents, standardized on the fitting people, through a
coupling flow (stage 249's noise249.make_flow), multiplied back, then mixed into 32 units (stage 182's mixing,
memorisation.mixing). Two families per box, A and B, each with its own flow and mixing, at three curvatures: none, g*/2
and g*, where g* is where W recovers the latents from the curved form at R2 .9 (held-out people, averaged over the
latents and the world's 8 A forms; bisection). The same representation stands on both sides, as for an ideal code.

    null (a)  |P(A_i) - P(B_j)| and |Q(A_i) - Q(B_j)|, all nine (i, j), pooled over the boxes and both sides as R1, R3 do
    null (b)  G(A_i) and G(B_i), the six forms
    m         max(.02, the 95th percentile over the worlds); any m above .05: the stage stops and goes back to the user
    power     described: A0 without a quarter of the shared latents (R1, R2), and A0 with three of its scan's own
              latents (R3), each against A0 with the 1,000 paired resamples; CCA is described beside them

    python noise261.py run OUT_DIR [--workers 14] [--quick]

--quick (the test only): 300 and 100 people, 2 boxes, k = 4 at one level, one draw; its file says so and score261's
gate G0 refuses it. Everything here is made up.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import core261 as K

STAGE = 261
FULL = {"n_fit": 1121, "n_read": 431, "boxes": 8, "ks": [4, 8, 16], "levels": [0.2, 0.4, 0.6], "draws": [0, 1]}
QUICK = {"n_fit": 300, "n_read": 100, "boxes": 2, "ks": [4], "levels": [0.4], "draws": [0]}
VOXELS, OWN, HIDDEN, SIGMA0 = 512, 8, 32, 0.5
RECOVERY, CAL_DRAW, CAL_BOXES = 0.9, 99, 2
P_TOL, R_TOL, STEPS = 0.01, 0.003, 14
T_RANGE, G_START, G_MAX = (0.02, 20.0), 1.0, 64.0
SIDES = ("T1", "FLAIR")
FORMS = tuple(f"{fam}{i}" for fam in "AB" for i in range(3))
PAIRS = tuple((f"A{i}", f"B{j}") for i in range(3) for j in range(3))
FLOW_STREAM = 2610  # the flows' and mixings' own random stream, apart from the worlds'


def rows(plan):
    return np.arange(plan["n_fit"]), np.arange(plan["n_fit"], plan["n_fit"] + plan["n_read"])


def box_world(plan, k, t, key):
    """One made-up box: shared latents s (n, k), each scan's own latents and its voxels. The draws do not depend on t."""
    rng = np.random.default_rng([STAGE, *key])
    n = plan["n_fit"] + plan["n_read"]
    s = rng.standard_normal((n, k))
    own, scans = {}, {}
    for side in SIDES:
        u = rng.standard_normal((n, OWN))
        d = k + OWN
        lin = rng.standard_normal((d, VOXELS)) / np.sqrt(d)
        a1 = rng.standard_normal((d, HIDDEN)) / np.sqrt(d)
        b1 = rng.standard_normal(HIDDEN) * 0.5
        a2 = rng.standard_normal((HIDDEN, VOXELS)) / np.sqrt(HIDDEN)
        eps = rng.standard_normal((n, VOXELS))
        z = np.hstack([s, t * u])
        scans[side] = (z @ lin + np.tanh(z @ a1 + b1) @ a2 + t * SIGMA0 * eps).astype(np.float32)
        own[side] = u
    return s, own, scans


def components(plan, scans):
    import region_adni as R

    tr, _ = rows(plan)
    return R.pcs(scans["T1"][tr], scans["T1"]), R.pcs(scans["FLAIR"][tr], scans["FLAIR"])


def point(y, yhat):
    return float(K.share(y, yhat, np.ones((1, len(y))))[0])


def p_own(plan, k, t):
    """W's P(own 64 components), both sides of the calibration boxes."""
    tr, te = rows(plan)
    vals = []
    for b in range(CAL_BOXES):
        _, _, scans = box_world(plan, k, t, (k, CAL_DRAW, b))
        tc, fc = components(plan, scans)
        for x, y in ((tc, fc), (fc, tc)):
            (p, _), _ = K.predict(x, None, y, tr, te)
            vals.append(point(y[te], p))
    return float(np.mean(vals))


def calibrate_t(job):
    """t for one (k, level): bisection on log t, P falling as t grows."""
    plan, k, target = job
    lo, hi = np.log(T_RANGE[0]), np.log(T_RANGE[1])
    trail = []
    for _ in range(STEPS):
        mid = (lo + hi) / 2
        p = p_own(plan, k, float(np.exp(mid)))
        trail.append((round(float(np.exp(mid)), 5), round(p, 4)))
        if abs(p - target) <= P_TOL:
            break
        lo, hi = (mid, hi) if p > target else (lo, mid)
    return {"k": k, "target": target, "t": trail[-1][0], "P own": trail[-1][1], "trail": trail}


def flow_form(s, sd, key, family, gamma, mix):
    import noise249 as N249

    forward = N249.make_flow(np.random.default_rng([FLOW_STREAM, *key, family]), s.shape[1], gamma)[0]
    return (forward(s / sd) * sd) @ mix


def mixings(key, k):
    import noise249 as N249

    m = lambda i, d: N249.MEM.mixing(np.random.default_rng([FLOW_STREAM, *key, i]), d, K.WIDTH)  # noqa: E731
    return {"A": m(2, k), "B": m(3, k), "miss": m(4, k - k // 4), "own3": m(5, k + 3)}


def recovery(plan, k, t, world, gamma):
    """W recovering the shared latents from the A form at curvature gamma: R2 on the held-out people, averaged over the
    latents and the world's boxes."""
    tr, te = rows(plan)
    vals = []
    for b in range(plan["boxes"]):
        key = (*world, b)
        s, _, _ = box_world(plan, k, t, key)
        rep = flow_form(s, s[tr].std(0), key, 0, gamma, mixings(key, k)["A"])
        (p, _), _ = K.predict(rep, None, s, tr, te)
        vals.append(float(K.column_r2(s[te], p).mean()))
    return float(np.mean(vals))


def calibrate_g(job):
    """g* for one world: where the recovery falls to .9 (doubling, then bisection)."""
    plan, k, t, world = job
    trail = [(0.0, round(recovery(plan, k, t, world, 0.0), 4))]
    hi = G_START
    while True:
        r = recovery(plan, k, t, world, hi)
        trail.append((hi, round(r, 4)))
        if r < RECOVERY or hi >= G_MAX:
            break
        hi *= 2
    lo = hi / 2 if hi > G_START else 0.0
    g, r = hi, r
    for _ in range(STEPS):
        if abs(r - RECOVERY) <= R_TOL:
            break
        g = (lo + hi) / 2
        r = recovery(plan, k, t, world, g)
        trail.append((round(g, 5), round(r, 4)))
        lo, hi = (g, hi) if r > RECOVERY else (lo, g)
    half = recovery(plan, k, t, world, g / 2)
    return {"world": world, "g*": g, "recovery at g*": r, "recovery at g*/2": half, "trail": trail}


def read_box(job):
    """Every measure of one box, as score261 measures the real ones."""
    plan, k, t, gstar, key, counts = job
    tr, te = rows(plan)
    s, own, scans = box_world(plan, k, t, key)
    tc, fc = components(plan, scans)
    vt, vf, rho = K.cca(tc, fc, tr)
    mix, sd = mixings(key, k), s[tr].std(0)
    shared = {f"{fam}{i}": flow_form(s, sd, key, j, g, mix[fam])
              for j, fam in enumerate("AB") for i, g in enumerate((0.0, gstar / 2, gstar))}
    shared["miss"] = s[:, :k - k // 4] @ mix["miss"]
    reps = {side: {**shared, "own3": np.hstack([s, own[side][:, :3]]) @ mix["own3"], "cca": cca}
            for side, cca in (("T1", vt), ("FLAIR", vf))}
    out = K.measures(tc, fc, reps, tr, te, counts)
    out["cca_dev"] = K.cca_check(vt, vf, rho, tr)
    return key, out


def pool(results, measure, rep):
    return np.mean([r[measure][f"{side}|{rep}"] for r in results for side in SIDES], axis=0)


def world_stats(results):
    """One world's pooled numbers, its null statistics and its power items (as values over the resamples)."""
    p = {r: pool(results, "P", r) for r in ("own",) + FORMS + ("miss", "own3", "cca")}
    pg = {r: pool(results, "PG", r) for r in FORMS + ("miss", "own3", "cca")}
    q = {r: pool(results, "Q", r) for r in FORMS + ("miss", "own3", "cca")}
    return {
        "P": {r: float(v[0]) for r, v in p.items()},
        "G": {r: float(pg[r][0] - p[r][0]) for r in pg},
        "Q": {r: float(v[0]) for r, v in q.items()},
        "null a, |dP|": {f"{a}-{b}": float(abs(p[a][0] - p[b][0])) for a, b in PAIRS},
        "null a, |dQ|": {f"{a}-{b}": float(abs(q[a][0] - q[b][0])) for a, b in PAIRS},
        "null b, G": {r: float(pg[r][0] - p[r][0]) for r in FORMS},
        "power": {"R1 P(miss) - P(A0)": K.interval(p["miss"] - p["A0"]),
                  "R2 G(miss)": K.interval(pg["miss"] - p["miss"]),
                  "R3 Q(own3) - Q(A0)": K.interval(q["own3"] - q["A0"])},
        "described": {"P(cca) - P(A0)": K.interval(p["cca"] - p["A0"]), "G(cca)": K.interval(pg["cca"] - p["cca"]),
                      "Q(cca) - Q(A0)": K.interval(q["cca"] - q["A0"])},
        "cca_dev": max(r["cca_dev"] for r in results),
        "constant units dropped": int(sum(r["dropped"] for r in results)),
    }


def margins_of(worlds):
    stat = {"R1": [v for w in worlds for v in w["null a, |dP|"].values()],
            "R2": [v for w in worlds for v in w["null b, G"].values()],
            "R3": [v for w in worlds for v in w["null a, |dQ|"].values()]}
    q95 = {r: float(np.percentile(v, 95)) for r, v in stat.items()}
    return {r: max(K.MARGIN_FLOOR, v) for r, v in q95.items()}, q95, {r: len(v) for r, v in stat.items()}


def by_pair(worlds):
    """Described: the null statistics by curvature pair (0 none, 1 g*/2, 2 g*), largest value and median."""
    out = {}
    for name in ("null a, |dP|", "null a, |dQ|", "null b, G"):
        groups = {}
        for w in worlds:
            for key, v in w[name].items():
                groups.setdefault("".join(sorted(c for c in key if c.isdigit())), []).append(v)
        out[name] = {g: {"median": round(float(np.median(v)), 4), "max": round(float(np.max(v)), 4), "n": len(v)}
                     for g, v in sorted(groups.items())}
    return out


def power_of(worlds, m):
    """Described: in how many worlds each power item would pass its rule's bar in one seed."""
    tests = {"R1 P(miss) - P(A0)": lambda p, lo, hi: p <= -m["R1"] and hi < 0,
             "R2 G(miss)": lambda p, lo, hi: p >= m["R2"] and lo > 0,
             "R3 Q(own3) - Q(A0)": lambda p, lo, hi: p <= -m["R3"] and hi < 0}
    return {name: {"worlds passing": int(sum(test(*w["power"][name]) for w in worlds)), "of": len(worlds),
                   "median point": round(float(np.median([w["power"][name][0] for w in worlds])), 4)}
            for name, test in tests.items()}


def run(out_dir, workers, quick):
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise SystemExit("set OMP_NUM_THREADS=1 (and the BLAS thread counts) before running")
    import noise249 as N249

    if "/stage249/" not in N249.__file__ or "/stage240/" not in N249.MEM.__file__:
        raise SystemExit(f"the flows or the mixing come from the wrong place: {N249.__file__}, {N249.MEM.__file__}")
    plan = QUICK if quick else FULL
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    say = lambda text: print(f"[{time.time() - t0:6.0f} s] {text}", flush=True)  # noqa: E731
    _, te = rows(plan)
    counts = K.counts_matrix(len(te))
    with ProcessPoolExecutor(workers) as pool_:
        settings = list(pool_.map(calibrate_t, [(plan, k, lv) for k in plan["ks"] for lv in plan["levels"]]))
        for c in settings:
            say(f"k {c['k']}, P own {c['target']}: t {c['t']} reads {c['P own']}")
        worlds = [(k, li, d) for k in plan["ks"] for li in range(len(plan["levels"])) for d in plan["draws"]]
        t_of = {(c["k"], li): c["t"] for c in settings for li, lv in enumerate(plan["levels"]) if c["target"] == lv}
        curv = list(pool_.map(calibrate_g, [(plan, w[0], t_of[w[:2]], w) for w in worlds]))
        g_of = {tuple(c["world"]): c["g*"] for c in curv}
        for c in curv:
            say(f"world {c['world']}: g* {c['g*']:.4g} (recovery {c['recovery at g*']:.3f}, at g*/2 "
                f"{c['recovery at g*/2']:.3f})")
        (out / "calibration.json").write_text(json.dumps({"plan": plan, "t": settings, "g": curv}, indent=1) + "\n")
        jobs = [(plan, w[0], t_of[w[:2]], g_of[w], (*w, b), counts) for w in worlds for b in range(plan["boxes"])]
        got = {}
        for i, (key, r) in enumerate(pool_.map(read_box, jobs), 1):
            got[key] = r
            if i % plan["boxes"] == 0:
                say(f"{i} of {len(jobs)} boxes read")
    stats = []
    for w in worlds:
        st = world_stats([got[(*w, b)] for b in range(plan["boxes"])])
        st.update({"world": list(w), "k": w[0], "level": plan["levels"][w[1]], "draw": w[2], "t": t_of[w[:2]],
                   "g*": g_of[w]})
        stats.append(st)
    margins, q95, n = margins_of(stats)
    stop = [r for r, v in margins.items() if v > K.MARGIN_CEILING]
    report = {"stage": STAGE, "quick": quick, "plan": plan, "worlds": len(stats), "margins": margins,
              "95th percentiles": q95, "values per null": n,
              "stop": (f"m above .05 for {', '.join(stop)}: the stage stops and goes back to the user" if stop else None),
              "null by curvature pair": by_pair(stats), "power (one seed's bar)": power_of(stats, margins),
              "largest CCA deviation": max(s["cca_dev"] for s in stats), "seconds": round(time.time() - t0)}
    (out / "worlds.json").write_text(json.dumps(stats, indent=1) + "\n")
    (out / "margins.json").write_text(json.dumps(report, indent=1) + "\n")
    say(f"margins {margins}; 95th percentiles {q95}" + (f"; STOP: {report['stop']}" if stop else ""))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out_dir")
    r.add_argument("--workers", type=int, default=14)
    r.add_argument("--quick", action="store_true")
    a = p.parse_args(sys.argv[1:] if argv is None else argv)
    run(a.out_dir, a.workers, a.quick)


if __name__ == "__main__":
    main()
