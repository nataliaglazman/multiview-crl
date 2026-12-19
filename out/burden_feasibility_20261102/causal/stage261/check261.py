"""Stage 261's two checks after its noise check stopped it (plan in causal/stage261/NOTES.md, written 18 Dec 21:55
before any of their results; made-up data only). The user, through session d5a01eb4: "Send them".

    grid   the noise check's 18 worlds, boxes 0 and 1, read again at 1,121 fitting people with W's choices kept: the
           share of fits at each end of W's gamma and alpha grids, by measure and curvature. If more than a tenth of the
           curved forms' fits reading above .02 (at least 20) in a measure take the largest gamma (the smallest alpha),
           the 36 boxes are read again with gammas 1, 3, 10 (alphas 1e-4, 1e-5) added and the null statistics compared.
    size   worlds k 4, 8, 16 at P(own) .2 and .6, draw 0, boxes 0 and 1: the same people plus 1,565 more fitting people
           drawn from the same maps (2,686), the same forms; the null statistics at both sizes.

Each box is read with the six forms only: P of the six and of the own components, Q of the six, G of the four curved
(noise261's measures otherwise; `test` checks a box equals noise261.read_box's).

    python check261.py run OUT_DIR [--workers 14]
    python check261.py test
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

import core254 as C
import core261 as K
import noise261 as N

HERE = Path(__file__).resolve().parent
EXTRA, EXTRA_STREAM = 1565, 1565
FORMS, CURVED = N.FORMS, ("A1", "A2", "B1", "B2")
CURVATURE = {"A0": 0, "B0": 0, "A1": 1, "B1": 1, "A2": 2, "B2": 2}
CALLS = ("own", "A0", "B0", "A1", "A2", "B1", "B2", "Q")
WIDE_GAMMAS, SMALL_ALPHAS = (1.0, 3.0, 10.0), (1e-5, 1e-4)
GRID_WORLDS = [(k, li, d) for k in (4, 8, 16) for li in range(3) for d in (0, 1)]
SIZE_WORLDS = [(k, li, 0) for k in (4, 8, 16) for li in (0, 2)]
BOXES = (0, 1)
SIZES = {"1,121": 0, "2,686": EXTRA}


def grid_of(name):
    gammas = K.GAMMAS + (WIDE_GAMMAS if name in ("wide gamma", "both") else ())
    alphas = (SMALL_ALPHAS if name in ("small alpha", "both") else ()) + tuple(C.ALPHAS)
    return gammas, alphas


def nested_box(plan, k, t, key, extra):
    """noise261.box_world's box, its people, maps and noise unchanged, and `extra` more people from the same maps (their
    own random stream). Rows: the box's fitting people, the extra people, then its reading people."""
    rng = np.random.default_rng([N.STAGE, *key])
    more = np.random.default_rng([N.STAGE, *key, EXTRA_STREAM])
    n_fit, n = plan["n_fit"], plan["n_fit"] + plan["n_read"]
    s = rng.standard_normal((n, k))
    s2 = more.standard_normal((extra, k))
    own, scans = {}, {}
    for side in N.SIDES:
        u = rng.standard_normal((n, N.OWN))
        d = k + N.OWN
        lin = rng.standard_normal((d, N.VOXELS)) / np.sqrt(d)
        a1 = rng.standard_normal((d, N.HIDDEN)) / np.sqrt(d)
        b1 = rng.standard_normal(N.HIDDEN) * 0.5
        a2 = rng.standard_normal((N.HIDDEN, N.VOXELS)) / np.sqrt(N.HIDDEN)
        eps = rng.standard_normal((n, N.VOXELS))
        u2, eps2 = more.standard_normal((extra, N.OWN)), more.standard_normal((extra, N.VOXELS))

        def voxels(s_, u_, e_):
            z = np.hstack([s_, t * u_])
            return (z @ lin + np.tanh(z @ a1 + b1) @ a2 + t * N.SIGMA0 * e_).astype(np.float32)

        x, x2 = voxels(s, u, eps), voxels(s2, u2, eps2)
        scans[side] = np.vstack([x[:n_fit], x2, x[n_fit:]])
        own[side] = np.vstack([u[:n_fit], u2, u[n_fit:]])
    return np.vstack([s[:n_fit], s2, s[n_fit:]]), own, scans


def w_call(first, second, target, tr, te, grid):
    """Reader W (core261.predict's call) on one grid: [(alone, picks)] or [(alone, picks), (beside, picks)]."""
    gammas, alphas = grid_of(grid)
    mu = target[tr].mean(0)
    extras = {} if second is None else {"P": [second]}
    r = C.read_chain(first, None, extras, [target[tr] - mu], [(tr, te)], gammas=gammas, alphas=alphas,
                     triples=K.WEIGHTS)
    out = [(r["B"]["pred"][te] + mu, r["B"]["picks"][0])]
    if second is not None:
        out.append((r["P"]["pred"][te] + mu, r["P"]["picks"][0]))
    return out


def task(job):
    """One W call of one box and side. job: (size, grid, world, box, side, call, t, g*, plan); call "rec" is W
    recovering the latents from the g* form A2."""
    import region_adni as R

    size, grid, world, b, side, call, t, gstar, plan = job
    k, key = world[0], (*world, b)
    extra = plan.get("extra", EXTRA) if size == "2,686" else 0  # the test plan carries its own, smaller number
    s, own, scans = nested_box(plan, k, t, key, extra)
    n_fit = plan["n_fit"] + extra
    tr, te = np.arange(n_fit), np.arange(n_fit, n_fit + plan["n_read"])
    mix, sd = N.mixings(key, k), s[:plan["n_fit"]].std(0)
    forms = {f"{fam}{i}": N.flow_form(s, sd, key, j, g, mix[fam])
             for j, fam in enumerate("AB") for i, g in enumerate((0.0, gstar / 2, gstar))}
    ones = np.ones((1, len(te)))
    out = {"P": {}, "PG": {}, "Q": {}, "fits": []}

    def fits(kind, name, picks, y, yhat):
        r2 = K.column_r2(y, yhat)
        out["fits"] += [(kind, name, float(p[1]), float(p[2]), bool(r > K.SEEN)) for p, r in zip(picks, r2)]

    if call == "rec":
        [(p, pk)] = w_call(forms["A2"], None, s, tr, te, grid)
        out["rec"] = float(K.column_r2(s[te], p).mean())
        return job[:6], out
    tc, fc = R.pcs(scans["T1"][tr], scans["T1"]), R.pcs(scans["FLAIR"][tr], scans["FLAIR"])
    mine, y = (tc, fc) if side == "T1" else (fc, tc)
    if call == "own":
        [(p, pk)] = w_call(mine, None, y, tr, te, grid)
        out["P"]["own"] = float(K.share(y[te], p, ones)[0])
        fits("P", "own", pk, y[te], p)
    elif call in FORMS:
        res = w_call(forms[call], mine if call in CURVED else None, y, tr, te, grid)
        out["P"][call] = float(K.share(y[te], res[0][0], ones)[0])
        fits("P", call, res[0][1], y[te], res[0][0])
        if call in CURVED:
            out["PG"][call] = float(K.share(y[te], res[1][0], ones)[0])
            fits("PG", call, res[1][1], y[te], res[1][0])
    else:
        units = [K.standardized(forms[f], tr)[0] for f in FORMS]
        z = np.hstack(units)
        [(q, qk)] = w_call(y, None, z, tr, te, grid)
        at = 0
        for f, u in zip(FORMS, units):
            cols = slice(at, at + u.shape[1])
            out["Q"][f] = float(K.unit_mean(z[te][:, cols], q[:, cols], ones)[0])
            fits("Q", f, qk[cols], z[te][:, cols], q[:, cols])
            at += u.shape[1]
    return job[:6], out


# --- pooling ---------------------------------------------------------------------------------------------------------


def world_numbers(got, size, grid, world):
    """One world's P, G, Q pooled over its boxes and both sides, and its null statistics."""
    def mean(measure, name, call):
        return float(np.mean([got[(size, grid, world, b, side, call)][measure][name] for b in BOXES for side in N.SIDES]))

    p = {f: mean("P", f, f) for f in FORMS}
    p["own"] = mean("P", "own", "own")
    pg = {f: mean("PG", f, f) for f in CURVED}
    q = {f: mean("Q", f, "Q") for f in FORMS}
    return {"P": p, "G": {f: pg[f] - p[f] for f in CURVED}, "Q": q,
            "null a, |dP|": {f"{a}-{b}": abs(p[a] - p[b]) for a, b in N.PAIRS},
            "null a, |dQ|": {f"{a}-{b}": abs(q[a] - q[b]) for a, b in N.PAIRS},
            "null b, G": {f: pg[f] - p[f] for f in CURVED}}


def margins(worlds):
    stat = {"R1": [v for w in worlds for v in w["null a, |dP|"].values()],
            "R2": [v for w in worlds for v in w["null b, G"].values()],
            "R3": [v for w in worlds for v in w["null a, |dQ|"].values()]}
    return {r: round(float(np.percentile(v, 95)), 4) for r, v in stat.items()}


def tally(got, size, grid):
    """Per measure and curvature: fits at each end of the gamma and alpha grids, over all fits and those reading > .02."""
    gammas, alphas = grid_of(grid)
    out = {}
    for key, r in got.items():
        if key[:2] != (size, grid):
            continue
        for kind, name, g, a, seen in r["fits"]:
            c = "own" if name == "own" else str(CURVATURE[name])
            for group in ("all", "read above .02") if seen else ("all",):
                row = out.setdefault(f"{kind} curvature {c}", {}).setdefault(group, dict.fromkeys(
                    ("fits", "top gamma", "bottom gamma", "top alpha", "bottom alpha"), 0))
                row["fits"] += 1
                row["top gamma"] += g == gammas[-1]
                row["bottom gamma"] += g == gammas[0]
                row["top alpha"] += a == alphas[-1]
                row["bottom alpha"] += a == alphas[0]
    return {k: {g: {**v, **{f"share {e}": round(v[e] / v["fits"], 4) for e in ("top gamma", "bottom gamma", "top alpha",
                                                                                "bottom alpha")}}
                for g, v in groups.items()} for k, groups in sorted(out.items())}


def grid_decision(t):
    """Check 1's rule: for each measure, the curved forms' fits reading above .02 (at least 20)."""
    need = {"top gamma": False, "bottom alpha": False}
    detail = {}
    for kind in ("P", "PG", "Q"):
        rows = [t.get(f"{kind} curvature {c}", {}).get("read above .02") for c in ("1", "2")]
        rows = [r for r in rows if r]
        n = sum(r["fits"] for r in rows)
        if n < K.MIN_FITS:
            detail[kind] = {"fits": n, "judged": False}
            continue
        shares = {e: sum(r[e] for r in rows) / n for e in need}
        detail[kind] = {"fits": n, **{f"share {e}": round(v, 4) for e, v in shares.items()}}
        for e, v in shares.items():
            need[e] |= v > 0.10
    grid = {(False, False): None, (True, False): "wide gamma", (False, True): "small alpha", (True, True): "both"}[
        (need["top gamma"], need["bottom alpha"])]
    return grid, detail


def by_pair(worlds):
    out = {}
    for name in ("null a, |dP|", "null a, |dQ|", "null b, G"):
        groups = {}
        for w in worlds:
            for key, v in w[name].items():
                groups.setdefault("".join(sorted(c for c in key if c.isdigit())), []).append(v)
        out[name] = {g: {"median": round(float(np.median(v)), 4), "max": round(float(np.max(v)), 4), "n": len(v)}
                     for g, v in sorted(groups.items())}
    return out


# --- the run ---------------------------------------------------------------------------------------------------------


def jobs_for(size, grid, worlds, cal, plan, rec=False):
    calls = CALLS + (("rec",) if rec else ())
    out = []
    for w in worlds:
        t, g = cal["t"][w[:2]], cal["g"][w]
        for b in BOXES:
            for side in N.SIDES:
                for call in calls:
                    if call == "rec" and side != "T1":
                        continue
                    out.append((size, grid, w, b, side, call, t, g, plan))
    heavy = lambda j: (j[0] != "1,121", j[5] in CURVED, j[5] == "Q")  # noqa: E731
    return sorted(out, key=heavy, reverse=True)


def calibration(path=HERE / "noise" / "calibration.json"):
    c = json.loads(Path(path).read_text())
    levels = c["plan"]["levels"]
    t = {(x["k"], levels.index(x["target"])): x["t"] for x in c["t"]}
    g = {tuple(x["world"]): x["g*"] for x in c["g"]}
    return {"t": t, "g": g}


def run(out_dir, workers):
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise SystemExit("set OMP_NUM_THREADS=1 (and the BLAS thread counts) before running")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    say = lambda text: print(f"[{time.time() - t0:6.0f} s] {text}", flush=True)  # noqa: E731
    cal, plan = calibration(), N.FULL
    base = jobs_for("1,121", "standard", GRID_WORLDS, cal, plan)
    base += [j for j in jobs_for("1,121", "standard", SIZE_WORLDS, cal, plan, rec=True) if j[5] == "rec"]
    big = jobs_for("2,686", "standard", SIZE_WORLDS, cal, plan, rec=True)
    got, report = {}, {"stage": 261, "check": "two checks after the stop", "plan": "NOTES.md, 18 Dec 21:55"}
    with ProcessPoolExecutor(workers) as pool:
        pending = {pool.submit(task, j): j for j in big + base}
        base_left, wide_grid, shown = len(base), None, 0
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for f in done:
                j = pending.pop(f)
                key, r = f.result()
                got[key] = r
                if j[:2] == ("1,121", "standard"):
                    base_left -= 1
                    if base_left == 0:
                        t1 = tally(got, "1,121", "standard")
                        wide_grid, detail = grid_decision(t1)
                        worlds = [world_numbers(got, "1,121", "standard", w) for w in GRID_WORLDS]
                        report["check 1"] = {"tally (standard grid)": t1, "rule": detail, "wider grid": wide_grid,
                                             "margins on the 36 boxes (standard grid)": margins(worlds),
                                             "by curvature pair (standard grid)": by_pair(worlds)}
                        (out / "check261.json").write_text(json.dumps(report, indent=1) + "\n")
                        say(f"check 1: {detail}; wider grid: {wide_grid}; margins on the 36 boxes {margins(worlds)}")
                        if wide_grid:
                            for wj in jobs_for("1,121", wide_grid, GRID_WORLDS, cal, plan):
                                pending[pool.submit(task, wj)] = wj
            n_big = sum(1 for k in got if k[0] == "2,686")
            if n_big // 16 > shown:
                shown = n_big // 16
                say(f"{n_big} of {len(big)} calls at 2,686 done; {len(pending)} calls left")
    if wide_grid:
        worlds = [world_numbers(got, "1,121", wide_grid, w) for w in GRID_WORLDS]
        report["check 1"].update({f"tally ({wide_grid})": tally(got, "1,121", wide_grid),
                                  f"margins on the 36 boxes ({wide_grid})": margins(worlds),
                                  f"by curvature pair ({wide_grid})": by_pair(worlds)})
    sizes = {}
    for size in SIZES:
        worlds = [world_numbers(got, size, "standard", w) for w in SIZE_WORLDS]
        rec = {str(list(w)): round(float(np.mean([got[(size, "standard", w, b, "T1", "rec")]["rec"] for b in BOXES])), 4)
               for w in SIZE_WORLDS}
        sizes[size] = {"margins on the 12 boxes": margins(worlds), "by curvature pair": by_pair(worlds),
                       "recovery of the latents from the g* form": rec, "worlds": worlds,
                       "P(own)": {str(list(w)): round(x["P"]["own"], 4) for w, x in zip(SIZE_WORLDS, worlds)}}
    ratio = {}
    for name in ("null a, |dP|", "null a, |dQ|", "null b, G"):
        r = [sizes["2,686"]["worlds"][i][name][p] / sizes["1,121"]["worlds"][i][name][p]
             for i in range(len(SIZE_WORLDS)) for p in sizes["1,121"]["worlds"][i][name]
             if abs(sizes["1,121"]["worlds"][i][name][p]) > 0.01]
        ratio[name] = {"median ratio (statistics above .01 at 1,121)": round(float(np.median(r)), 3), "n": len(r)}
    report["check 2"] = {**{f"at {s}": {k: v for k, v in sizes[s].items() if k != "worlds"} for s in SIZES},
                         "2,686 over 1,121": ratio,
                         "falls under .05": {r: sizes["2,686"]["margins on the 12 boxes"][r] < 0.05 for r in ("R1", "R2", "R3")},
                         "worlds": {s: sizes[s]["worlds"] for s in SIZES}}
    report["seconds"] = round(time.time() - t0)
    (out / "check261.json").write_text(json.dumps(report, indent=1) + "\n")
    say(f"check 2: margins at 1,121 {sizes['1,121']['margins on the 12 boxes']}, at 2,686 "
        f"{sizes['2,686']['margins on the 12 boxes']}; ratios {ratio}")
    return report


# --- the plumbing test -----------------------------------------------------------------------------------------------


def test():
    plan = dict(N.QUICK, extra=200)
    k, t, g, world, b = 4, 0.82836, 5.5, (4, 1, 0), 0
    key = (*world, b)
    s0, own0, sc0 = N.box_world(plan, k, t, key)
    s1, own1, sc1 = nested_box(plan, k, t, key, 0)
    assert np.array_equal(s0, s1) and all(np.array_equal(sc0[x], sc1[x]) and np.array_equal(own0[x], own1[x]) for x in N.SIDES)
    s2, own2, sc2 = nested_box(plan, k, t, key, 200)
    keep = np.r_[np.arange(300), np.arange(500, 600)]
    assert np.array_equal(s2[keep], s0) and all(np.array_equal(sc2[x][keep], sc0[x]) for x in N.SIDES)
    assert s2.shape == (600, 4) and not np.allclose(s2[300:500].std(0), 0)
    print("the extra people leave the box's own people untouched", flush=True)
    rng = np.random.default_rng(9)
    a, bb, y = rng.standard_normal((120, 6)), rng.standard_normal((120, 9)), rng.standard_normal((120, 3))
    tr, te = np.arange(90), np.arange(90, 120)
    mine = w_call(a, bb, y, tr, te, "standard")
    (p, pg), (pk, pgk) = K.predict(a, bb, y, tr, te)
    assert np.array_equal(mine[0][0], p) and np.array_equal(mine[1][0], pg) and mine[1][1] == pgk
    print("w_call on the standard grid is core261.predict", flush=True)
    got = {}
    for side in N.SIDES:
        for call in CALLS:
            key6, r = task(("1,121", "standard", world, b, side, call, t, g, plan))
            got[key6] = r
    counts = np.ones((1, plan["n_read"]))
    _, ref = N.read_box((plan, k, t, g, key, counts))
    worst = 0.0
    for side in N.SIDES:
        for f in FORMS + ("own",):
            call = f
            worst = max(worst, abs(got[("1,121", "standard", world, b, side, call)]["P"][f] - ref["P"][f"{side}|{f}"][0]))
        for f in CURVED:
            worst = max(worst, abs(got[("1,121", "standard", world, b, side, f)]["PG"][f] - ref["PG"][f"{side}|{f}"][0]))
        for f in FORMS:
            worst = max(worst, abs(got[("1,121", "standard", world, b, side, "Q")]["Q"][f] - ref["Q"][f"{side}|{f}"][0]))
    assert worst < 1e-10, worst
    print(f"a box read here equals noise261.read_box's measures (largest difference {worst:.1e})", flush=True)
    for side in N.SIDES:
        for call in ("A2", "Q"):
            _, r = task(("2,686", "standard", world, b, side, call, t, g, plan))
            assert all(np.isfinite(v) for m in ("P", "PG", "Q") for v in r[m].values())
    _, r = task(("2,686", "wide gamma", world, b, "T1", "rec", t, g, plan))
    assert 0 < r["rec"] <= 1 and all(f[2] in grid_of("wide gamma")[0] for f in r["fits"])
    print(f"the larger fitting set and the wider grid run (recovery {r['rec']:.3f})", flush=True)
    print("CHECK261 test passes", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out_dir")
    r.add_argument("--workers", type=int, default=14)
    sub.add_parser("test")
    a = p.parse_args(sys.argv[1:] if argv is None else argv)
    if a.cmd == "test":
        test()
    else:
        run(a.out_dir, a.workers)


if __name__ == "__main__":
    main()
