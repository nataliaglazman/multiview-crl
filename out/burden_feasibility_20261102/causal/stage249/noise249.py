"""Stage 249's re-encoding null (rules in causal/stage249/NOTES.md, written 17 Dec 2026 10:43, before this code and
before any result). Stage 240's N0 generator (noise240.generate) with every seed carrying the same 14 latent
directions, each seed through its own invertible coupling flow (N0R); calibrated to C blind to Delta_J (the sweeps
build W, S and the image only, never J); then rule J's margin from N0R's full draws, power from N1R (stage 240's N1 at
q = 6 with the same flows), and stage 240's held-out Delta_J re-read (rule J'). Torch-free; simulated data only.

  python noise249.py calibrate DIR [--workers 8]       # steps 1 and 2 and the confirmation -> DIR/calibration.json
  python noise249.py draw OUT.json --scenario N0R|N1R --mode codes|calib|full --calibration DIR/calibration.json
                     [--draws 200] [--start 0] [--workers 8] [--pair KEY] [--set k=v ...]
  python noise249.py rules OUT.json --calibration DIR/calibration.json --null N0R.json --power N1R.json

Run with PYTHONPATH=<stage249>:<stage240>:<stage187>:<stage219>:out/burden_feasibility_20261102:
out/regional_pilot_20261028/shim:. (gate G2: core240, memorisation, seed_stability and noise240 come from
causal/stage240/, unchanged).
"""

import argparse
import itertools
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

import core240 as C
import memorisation as MEM
import noise240 as N

BASE_SEED = 249  # the flows' and the shared directions' own stream: [249, draw, q]; the main stream is N's [240, draw, q]
LAYERS, HIDDEN = 3, 16
DEFAULTS = dict(N.DEFAULTS) | {"gamma": 0.0, "shared": 1.0, "kappa": 1.0}
SCENARIOS = {"N0R": {"q": 0, "shared": 1.0}, "N1R": {"q": 6, "shared": 0.0}, "N0": {"q": 0, "shared": 0.0}}
VARIED = ("gamma", "fp", "noise", "kappa")

# --- calibration (NOTES.md, "Calibration") ------------------------------------------------------------------------------
GAMMAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5)
FPS = (0.09, 0.18, 0.27, 0.36)
NOISES = (0.05, 0.10, 0.15)
KAPPAS = (1.0, 0.85, 0.7, 0.55, 0.4)
STEP1_DRAWS, STEP2_DRAWS, CONFIRM_DRAWS = (500, 501), (502, 503), (504, 505, 506, 507)
STEP2_MAX = 6
RANGE_TOL = 0.03  # in D, a range's distance to its nearer end counts in units of its widening (.03)
TARGETS = {  # name -> (centre or (low, high), tolerance)
    "a_new": (0.658, 0.03),
    "cross_seed": (0.87, 0.03),
    "own_train": ((0.54, 0.75), RANGE_TOL),
    "own_new": ((0.10, 0.26), RANGE_TOL),
    "M_whole": (0.186, 0.015),
    "M_own": (0.0935, 0.01),
    "readable_whole": (192, 48),
    "readable_own": (37, 10),
    "dK_whole": (0.002, 0.01),
    "dK_own": (-0.002, 0.01),
}
CODE_TARGETS = ("a_new", "cross_seed", "own_train", "own_new")
DESCRIBED = ("whole_train", "whole_new", "own_drop", "s", "w", "s_over_w")
POWER = 0.8  # N1R must read "adds" at m_J' in at least 80% of draws
DILUTION = 0.9  # described: the share of N0R's draws passing stage 240's gate S_J
SW_C, SW_NEAR = N.REALISM["s_over_w"], 0.05
REAL = Path(__file__).resolve().parent.parent / "stage240" / "run" / "score.json"


# --- the generator --------------------------------------------------------------------------------------------------------


def make_flow(rng, d, gamma, layers=LAYERS, hidden=HIDDEN):
    """A seed's flow on d standardized coordinates: `layers` times rotate (x @ Q), shift the second half by
    gamma * tanh(a W1 + b1) W2 of the first half a, rotate back (x @ Q'). Returns (forward, inverse). The parameters
    are drawn whatever gamma is, so every gamma sees the same flows; at gamma = 0 both return their input unchanged."""
    half = d // 2
    params = []
    for _ in range(layers):
        q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        w1 = rng.standard_normal((half, hidden)) / np.sqrt(half)
        b1 = rng.standard_normal(hidden) * 0.5
        w2 = rng.standard_normal((hidden, d - half)) / np.sqrt(hidden)
        params.append((q, w1, b1, w2))

    def layer(x, q, w1, b1, w2, sign):
        y = x @ q
        a = y[:, :half]
        return np.hstack([a, y[:, half:] + sign * gamma * np.tanh(a @ w1 + b1) @ w2]) @ q.T

    def forward(x):
        if gamma == 0:
            return x
        for p in params:
            x = layer(x, *p, 1.0)
        return x

    def inverse(x):
        if gamma == 0:
            return x
        for p in reversed(params):
            x = layer(x, *p, -1.0)
        return x

    return forward, inverse


def codes_part(rng, rng2, prm):
    """noise240.generate's latents and codes, with N0R's two changes: every seed carries the same directions (if
    `shared`; the per-seed choice is still drawn from the main stream, so it runs as N0's), and each view's carried
    directions pass through the seed's own flow (on the directions divided by their SD over the training subjects, the
    result multiplied back) before the seed's mixing. Returns codes and what the measures need."""
    n = N.N_TRAIN + N.N_NEW
    lead = rng.standard_normal((n, N.D_LEAD)) * prm["decay"] ** np.arange(N.D_LEAD)
    fine = rng.standard_normal((n, N.D_FINE)) * prm["extra"]
    other = rng.standard_normal((n, N.D_OTHER)) * prm["extra"]
    mid = rng.standard_normal((n, N.D_MID)) * prm["mid"]
    latents = np.hstack([lead, fine, other, mid])
    seen = [latents + prm["view_noise"] * rng.standard_normal(latents.shape) for _ in range(2)]
    q, shared, gamma = int(prm["q"]), bool(prm["shared"]), float(prm["gamma"])
    if shared and q:
        raise ValueError("shared directions are anatomy-free (q = 0)")
    common = N.D_LEAD + N.D_FINE + rng2.choice(N.D_OTHER, N.CARRY, replace=False)
    flows = {s: make_flow(rng2, N.D_LEAD + N.CARRY, gamma)[0] for s in N.SEEDS}
    codes, carried_by = {}, {}
    for s in N.SEEDS:
        extra = np.concatenate([N.D_LEAD + rng.choice(N.D_FINE, q, replace=False),
                                N.D_LEAD + N.D_FINE + rng.choice(N.D_OTHER, N.CARRY - q, replace=False)])
        if shared:
            extra = common
        carried = np.concatenate([np.arange(N.D_LEAD), extra])
        carried_by[s] = carried
        sd = latents[:N.N_TRAIN][:, carried].std(0)
        w, h, f = MEM.mixing(rng, len(carried), N.UNITS), MEM.mixing(rng, len(MEM.PAIRS), N.UNITS), MEM.mixing(rng, N.FP, N.UNITS)
        u = rng.standard_normal((n, N.FP))
        views = []
        for v in range(2):
            fp = u.copy()
            fp[N.N_TRAIN:] = rng.standard_normal((N.N_NEW, N.FP))
            content = seen[v][:, carried]
            if gamma != 0:
                content = flows[s](content / sd) * sd
            views.append(content @ w + prm["curve"] * MEM.harmonics(seen[v][:, :N.D_LEAD]) @ h
                         + prm["fp"] * fp @ f + prm["noise"] * rng.standard_normal((n, N.UNITS)))
        z = np.stack(views)
        codes[s] = (z[:, :N.N_TRAIN], z[:, N.N_TRAIN:])
    return codes, {"lead": lead, "fine": fine, "mid": mid, "latents": latents, "seen": seen, "carried": carried_by}


def measures_part(rng, prm, keep):
    """noise240.generate's measures and image, the measures' noise SDs times kappa."""
    n = N.N_TRAIN + N.N_NEW
    lead, fine, mid, latents, seen = (keep[k] for k in ("lead", "fine", "mid", "latents", "seen"))
    loads_fine = np.zeros((N.D_FINE, N.MEASURES))
    for m in range(N.MEASURES):
        k = int(rng.integers(1, 3))
        loads_fine[rng.choice(N.D_FINE, k, replace=False), m] = rng.standard_normal(k) * prm["m_fine"]
    sd = np.exp(rng.uniform(np.log(prm["m_noise_lo"] * prm["kappa"]), np.log(prm["m_noise_hi"] * prm["kappa"]),
                            N.MEASURES))
    x = (lead @ (rng.standard_normal((N.D_LEAD, N.MEASURES)) * prm["m_lead"]) + fine @ loads_fine
         + MEM.harmonics(lead) @ (rng.standard_normal((len(MEM.PAIRS), N.MEASURES)) * prm["m_curve"])
         + mid @ (rng.standard_normal((N.D_MID, N.MEASURES)) * prm["m_mid"]) + sd * rng.standard_normal((n, N.MEASURES)))
    mix = rng.standard_normal((latents.shape[1], N.IMAGE)) / np.sqrt(latents.shape[1])
    img = np.stack([seen[v] @ mix + prm["img_noise"] * rng.standard_normal((n, N.IMAGE)) for v in range(2)])
    return x, img


def generate(rng, rng2, prm):
    """codes, the measures and the image, as noise240.generate returns them."""
    codes, keep = codes_part(rng, rng2, prm)
    return (codes, *measures_part(rng, prm, keep))


def streams(i, q):
    return np.random.default_rng([N.BASE_SEED, i, q]), np.random.default_rng([BASE_SEED, i, q])


# --- one draw -------------------------------------------------------------------------------------------------------------


def read_anatomy(rng, prm, keep, codes, parts, full):
    """Draw the readout's rows and read both tables: W, S and the image (calib), or with J and J20 too (full)."""
    x, img = measures_part(rng, prm, keep)
    whole = {f"W_s{s}": ("whole", N.UNITS, None, *codes[s]) for s in N.SEEDS}
    reps = dict(whole)
    groups, contrasts = {"W": list(whole), "S": [f"S_s{s}" for s in N.SEEDS]}, {"K": ("S", "W")}
    if full:
        reps.update(C.derived(parts, own=False))
        groups.update({"J": ["J"], "J20": ["J20"]})
        contrasts.update({"J": ("J", "W"), "J20": ("J20", "W")})
    else:  # never J: the S parts only, as C.derived builds them
        for s, p in parts.items():
            reps[f"S_s{s}"] = ("shared", p["shared"][0].shape[2], None, *p["shared"])
    reps["image"] = ("image", N.IMAGE, None, img[:, :N.N_TRAIN], img[:, N.N_TRAIN:])
    rows_tr = np.sort(rng.choice(N.N_TRAIN, N.R_TRAIN, replace=False))
    rows_he = np.sort(rng.choice(N.N_NEW, N.R_HELD, replace=False))
    return C.anatomy(reps, rows_tr, rows_he, x[:N.N_TRAIN][rows_tr], x[N.N_TRAIN:][rows_he], groups, contrasts,
                     log=lambda *_: None, sets=N.SIM_SETS)


def draw(job):
    """(index, scenario, parameters, mode, kappas) -> the draw's numbers. codes: stage 188's split, its realism and
    stage 219's agreement; calib: also W, S and the image read at each kappa (the main stream restored before each
    kappa's measures, so the kappas share the draw's subjects, codes and rows); full: W, S, J, J20 and the image at
    the parameters' kappa."""
    i, scenario, prm, mode, kappas = job
    t = time.time()
    q = int(prm["q"])
    rng, rng2 = streams(i, q)
    codes, keep = codes_part(rng, rng2, prm)
    out = {"draw": i, "scenario": scenario, "q": q, "mode": mode, "setting": {k: float(prm[k]) for k in VARIED}}
    parts, info = C.split(codes, MEM.fold_labels(N.N_TRAIN))
    out["realism"] = N.realism(parts, info) | N.agreement_sw(codes)
    if mode == "full":
        out["anatomy"] = read_anatomy(rng, prm, keep, codes, parts, full=True)
    elif mode == "calib":
        state = rng.bit_generator.state
        out["by_kappa"] = {}
        for kappa in kappas:
            rng.bit_generator.state = state
            out["by_kappa"][f"{kappa:g}"] = read_anatomy(rng, prm | {"kappa": kappa}, keep, codes, parts, full=False)
    out["seconds"] = round(time.time() - t, 1)
    return out


# --- running draws ----------------------------------------------------------------------------------------------------


def setting_key(prm, kappa=True):
    key = f"g{prm['gamma']:g}_fp{prm['fp']:g}_n{prm['noise']:g}"
    return key + (f"_k{prm['kappa']:g}" if kappa else "")


def run_jobs(out, jobs, workers, label):
    """Run (index, scenario, prm, mode, kappas) jobs into OUT (JSON, rewritten after each draw); draws already in OUT
    (same index, scenario, mode and setting) are kept, not redrawn."""
    path = Path(out)
    done = json.loads(path.read_text())["draws"] if path.exists() else []
    have = {(r["draw"], r["scenario"], r["mode"], setting_key(r["setting"])) for r in done}
    todo = [j for j in jobs if (j[0], j[1], j[3], setting_key(j[2])) not in have]
    result = {"label": label, "base_seeds": [N.BASE_SEED, BASE_SEED], "draws": done}
    print(f"{label}: {len(jobs)} draws, {len(jobs) - len(todo)} already in {path.name}, {workers} workers", flush=True)
    if not todo:
        return done
    t = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        for k, r in enumerate(pool.imap_unordered(draw, todo), 1):
            result["draws"].append(r)
            path.write_text(json.dumps(result, indent=1))
            print(f"{label} {k}/{len(todo)} ({time.time() - t:.0f} s): {brief(r)}", flush=True)
    print(f"DRAWN {path}", flush=True)
    return result["draws"]


def brief(r):
    s = r["setting"]
    bits = [f"draw {r['draw']} {r['scenario']} g {s['gamma']:g} fp {s['fp']:g} n {s['noise']:g}",
            " ".join(f"{k} {r['realism'][k]:.3f}" for k in ("a_new", "cross_seed", "own_train", "own_new"))]
    anats = [("", r["anatomy"])] if "anatomy" in r else [(f"k {k}: ", a) for k, a in r.get("by_kappa", {}).items()]
    for lab, a in anats:
        bits.append(lab + ", ".join(
            f"{t} M(W) {a[t]['M']['W'][C.RULE_SET]['point']:.3f} r {a[t]['readable']} "
            f"dK {a[t]['delta']['K'][C.RULE_SET]['point']:+.4f}" for t, _ in C.TABLES))
    return "; ".join(bits) + f" ({r['seconds']} s)"


# --- calibration ----------------------------------------------------------------------------------------------------------


def metrics(realism, anat=None):
    m = {k: float(realism[k]) for k in CODE_TARGETS + DESCRIBED}
    if anat is not None:
        for t, _ in C.TABLES:
            m[f"M_{t}"] = float(anat[t]["M"]["W"][C.RULE_SET]["point"])
            m[f"readable_{t}"] = float(anat[t]["readable"])
            m[f"dK_{t}"] = float(anat[t]["delta"]["K"][C.RULE_SET]["point"])
    return m


def meets(name, value):
    centre, tol = TARGETS[name]
    if isinstance(centre, tuple):
        return centre[0] <= value <= centre[1]
    return abs(value - centre) <= tol


def distance(means, names):
    """D: the sum over the targets of ((mean - target) / tolerance) ** 2; a range counts its distance to the nearer end."""
    total = 0.0
    for k in names:
        centre, tol = TARGETS[k]
        gap = max(centre[0] - means[k], 0.0, means[k] - centre[1]) if isinstance(centre, tuple) else means[k] - centre
        total += (gap / tol) ** 2
    return total


def cell(setting, rows, names):
    """One setting (or setting and kappa): the means over its draws, which targets they meet, D."""
    means = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    hit = {k: meets(k, means[k]) for k in names}
    return {"key": setting_key(setting), "setting": setting, "draws": len(rows), "means": means, "meets": hit,
            "passes": all(hit.values()), "misses": [k for k, v in hit.items() if not v], "D": distance(means, names)}


def ranked(cells):
    """The largest gamma first, ties by the smallest D."""
    return sorted(cells, key=lambda c: (-c["setting"]["gamma"], c["D"]))


def step1_cells(rows):
    by = {}
    for r in rows:
        by.setdefault(setting_key(r["setting"], kappa=False), []).append(r)
    return [cell(rs[0]["setting"], [metrics(r["realism"]) for r in rs], CODE_TARGETS) for rs in by.values()]


def kappa_cells(rows):
    by = {}
    for r in rows:
        for kappa, anat in r["by_kappa"].items():
            setting = r["setting"] | {"kappa": float(kappa)}
            by.setdefault(setting_key(setting), (setting, []))[1].append(metrics(r["realism"], anat))
    return [cell(setting, ms, tuple(TARGETS)) for setting, ms in by.values()]


def prm_of(setting, scenario):
    return DEFAULTS | SCENARIOS[scenario] | {k: float(setting[k]) for k in VARIED}


def calibrate(out_dir, workers):
    """Steps 1 and 2 and the confirmation (NOTES.md); J is never built. Writes OUT_DIR/calibration.json."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    res = {"rules": "causal/stage249/NOTES.md (17 Dec 2026 10:43)", "targets": TARGETS, "grid": {
        "gamma": GAMMAS, "fp": FPS, "noise": NOISES, "kappa": KAPPAS}, "draws": {
        "step1": STEP1_DRAWS, "step2": STEP2_DRAWS, "confirm": CONFIRM_DRAWS}}
    # step 1: the codes at every setting
    settings = [{"gamma": g, "fp": f, "noise": n, "kappa": 1.0} for g, f, n in itertools.product(GAMMAS, FPS, NOISES)]
    jobs = [(i, "N0R", prm_of(s, "N0R"), "codes", ()) for s in settings for i in STEP1_DRAWS]
    rows1 = run_jobs(d / "step1.json", jobs, workers, "step 1")
    cells1 = step1_cells([r for r in rows1 if r["draw"] in STEP1_DRAWS])
    passing1 = ranked([c for c in cells1 if c["passes"]])
    res["step1"] = {"cells": sorted(cells1, key=lambda c: c["key"]), "passing": [c["key"] for c in passing1]}
    if passing1:
        chosen1 = passing1[:STEP2_MAX]
    else:  # implementation note (written before any result): step 2 then takes the six settings nearest by D
        chosen1 = sorted(cells1, key=lambda c: c["D"])[:STEP2_MAX]
        res["step1"]["none_passed"] = True
    res["step1"]["to_step2"] = [c["key"] for c in chosen1]
    (d / "calibration.json").write_text(json.dumps(res, indent=1))
    print("step 1 passing:", [c["key"] for c in passing1], "-> step 2:", res["step1"]["to_step2"], flush=True)
    # step 2: the measures at each kappa for those settings
    jobs = [(i, "N0R", prm_of(c["setting"], "N0R"), "calib", KAPPAS) for c in chosen1 for i in STEP2_DRAWS]
    rows2 = run_jobs(d / "step2.json", jobs, workers, "step 2")
    cells2 = kappa_cells([r for r in rows2 if r["draw"] in STEP2_DRAWS])
    passing2 = ranked([c for c in cells2 if c["passes"]])
    res["step2"] = {"cells": sorted(cells2, key=lambda c: c["key"]), "passing": [c["key"] for c in passing2]}
    (d / "calibration.json").write_text(json.dumps(res, indent=1))
    print("step 2 passing:", res["step2"]["passing"], flush=True)
    # confirmation: the chosen pair on four fresh draws, else the next passing pair down
    res["confirm"], chosen = [], None
    for c in passing2:
        jobs = [(i, "N0R", prm_of(c["setting"], "N0R"), "calib", (c["setting"]["kappa"],)) for i in CONFIRM_DRAWS]
        rows = [r for r in run_jobs(d / "confirm.json", jobs, workers, f"confirm {c['key']}")
                if r["draw"] in CONFIRM_DRAWS and setting_key(r["setting"], kappa=False) == setting_key(c["setting"], False)]
        conf = cell(c["setting"], [metrics(r["realism"], r["by_kappa"][f"{c['setting']['kappa']:g}"]) for r in rows],
                    tuple(TARGETS))
        res["confirm"].append(conf)
        (d / "calibration.json").write_text(json.dumps(res, indent=1))
        if conf["passes"]:
            chosen = {"key": c["key"], "setting": c["setting"], "calibrated": True, "misses": [],
                      "step2": c, "confirmation": conf}
            break
    if chosen is None:
        if res["confirm"]:  # every passing pair missed on its confirmation: the nearest of them there
            best = min(res["confirm"], key=lambda c: c["D"])
            chosen = {"key": best["key"], "setting": best["setting"], "calibrated": False, "misses": best["misses"],
                      "confirmation": best, "why": "every passing pair missed a target on its confirmation draws"}
        else:  # no pair passed step 2: the nearest by D there, described on the confirmation draws too
            best = min(cells2, key=lambda c: c["D"])
            jobs = [(i, "N0R", prm_of(best["setting"], "N0R"), "calib", (best["setting"]["kappa"],))
                    for i in CONFIRM_DRAWS]
            rows = [r for r in run_jobs(d / "confirm.json", jobs, workers, f"confirm {best['key']}")
                    if r["draw"] in CONFIRM_DRAWS
                    and setting_key(r["setting"], kappa=False) == setting_key(best["setting"], False)]
            conf = cell(best["setting"], [metrics(r["realism"], r["by_kappa"][f"{best['setting']['kappa']:g}"])
                                          for r in rows], tuple(TARGETS))
            res["confirm"].append(conf)
            chosen = {"key": best["key"], "setting": best["setting"], "calibrated": False, "misses": best["misses"],
                      "step2": best, "confirmation": conf, "why": "no pair passed step 2"}
    res["chosen"] = chosen
    (d / "calibration.json").write_text(json.dumps(res, indent=1))
    print("CHOSEN", json.dumps({k: chosen[k] for k in ("key", "calibrated", "misses")}), flush=True)
    return res


# --- the reading --------------------------------------------------------------------------------------------------------


def load_draws(paths):
    rows = []
    for p in paths:
        rows += json.loads(Path(p).read_text())["draws"]
    return rows


def stats(values):
    v = np.asarray(values, float)
    return {"mean": float(v.mean()), "p2.5": float(np.percentile(v, 2.5)), "p50": float(np.median(v)),
            "p95": float(np.percentile(v, 95)), "p97.5": float(np.percentile(v, 97.5)), "draws": int(v.size)}


def rules(out, calibration, null_paths, power_paths, real_path=REAL):
    """m_J' and m_J20' from N0R's full draws, the power and dilution checks, rule J' on stage 240's held-out Delta_J
    and the fixed readings; the described numbers beside them."""
    cal = json.loads(Path(calibration).read_text())
    key = cal["chosen"]["key"]
    rows = [r for r in load_draws(null_paths + power_paths) if r["mode"] == "full"]
    null = [r for r in rows if r["scenario"] == "N0R" and setting_key(r["setting"]) == key]
    power = [r for r in rows if r["scenario"] == "N1R" and setting_key(r["setting"]) == key]
    if len({r["draw"] for r in null}) != len(null) or len({r["draw"] for r in power}) != len(power):
        raise SystemExit("a draw index appears twice")
    real = json.loads(Path(real_path).read_text())["anatomy"]
    res = {"chosen": cal["chosen"]["key"], "calibrated": cal["chosen"]["calibrated"],
           "misses": cal["chosen"]["misses"], "draws": {"N0R": len(null), "N1R": len(power)}, "tables": {},
           "realism": {}}
    for table, _ in C.TABLES:
        dj = [r["anatomy"][table]["delta"]["J"][C.RULE_SET]["point"] for r in null]
        m_j = C.margin(dj)
        m_j20 = C.margin([r["anatomy"][table]["delta"]["J20"][C.RULE_SET]["point"] for r in null])
        adds = [C.verdict_j(r["anatomy"][table]["delta"]["J"][C.RULE_SET], m_j) == "adds" for r in power]
        power_share = float(np.mean(adds)) if adds else float("nan")
        dilution = float(np.mean([C.gate_sj(r["anatomy"][table]["M"]) for r in null]))
        d_real = real[table]["delta"]["J"][C.RULE_SET]
        if d_real["point"] >= m_j and d_real["lo"] > 0:
            verdict = "stands"
        elif d_real["point"] < m_j:
            verdict = "not shown"
        else:
            verdict = "unresolved (the interval reaches 0)"
        if verdict == "stands":
            reading = ("stage 240's reading stands on this table: three seeds read more than any null that reproduces "
                       "C with no seed-specific anatomy, curved re-encoding included")
        elif verdict == "not shown" and power_share >= POWER:
            reading = ("stage 240's reading is withdrawn on this table; replaced by: the seeds joined read more, as "
                       "differently curved copies of one content would; whether each seed holds anatomy the others "
                       "lack is not shown")
        elif verdict == "not shown":
            reading = ("unresolved: at C's levels the null leaves no room to see seed-specific anatomy of N1's size "
                       f"(N1R reads 'adds' in {power_share:.0%} of draws, below {POWER:.0%})")
        else:
            reading = verdict
        if not cal["chosen"]["calibrated"]:
            conf = cal["chosen"].get("confirmation", {}).get("misses", [])
            reading += (f"; with an uncalibrated null (misses {', '.join(cal['chosen']['misses'])} on its step-2 draws"
                        + (f", {', '.join(conf)} on its confirmation draws" if conf else "") + ")")
        if dilution < DILUTION:
            reading += "; the null's joined code dilutes where C's did not"
        res["tables"][table] = {
            "m_J'": m_j, "m_J20'": m_j20, "real Delta_J": d_real, "rule J'": verdict, "reading": reading,
            "power (N1R adds at m_J')": power_share, "dilution (N0R passing gate S_J)": dilution,
            "N0R Delta_J": stats(dj), "N1R Delta_J": stats([r["anatomy"][table]["delta"]["J"][C.RULE_SET]["point"]
                                                            for r in power]) if power else None,
            "N0R Delta_K": stats([r["anatomy"][table]["delta"]["K"][C.RULE_SET]["point"] for r in null]),
            "real Delta_K": real[table]["delta"]["K"][C.RULE_SET],
            "N0R M(W)": stats([r["anatomy"][table]["M"]["W"][C.RULE_SET]["point"] for r in null]),
            "N0R readable": stats([r["anatomy"][table]["readable"] for r in null]),
            "described: CV replica Delta_J against m_J'": real[table]["delta"]["CV_J"][C.RULE_SET],
        }
    for k in CODE_TARGETS + DESCRIBED:
        res["realism"][k] = {"C": N.REALISM[k], "N0R": float(np.mean([r["realism"][k] for r in null])),
                             "N1R": float(np.mean([r["realism"][k] for r in power])) if power else None}
    sw = res["realism"]["s_over_w"]["N0R"]
    res["s_over_w"] = {"N0R": sw, "C": SW_C, "within .05": abs(sw - SW_C) <= SW_NEAR, "sentence": (
        "stage 219's 'real shared content the others lack' (s / w .77) is also within what curved re-encoding reads"
        if abs(sw - SW_C) <= SW_NEAR else "N0R's s / w is more than .05 from C's .768")}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


def near(out, paths, real_path=REAL):
    """Described (NOTES.md, added before any margin result): Delta_J at near-miss settings against stage 240's real
    held-out Delta_J (20 draws each, so the 95th percentile is rough)."""
    real = json.loads(Path(real_path).read_text())["anatomy"]
    res = {}
    for p in paths:
        rows = [r for r in json.loads(Path(p).read_text())["draws"] if r["mode"] == "full"]
        key = setting_key(rows[0]["setting"])
        assert all(setting_key(r["setting"]) == key for r in rows)
        res[key] = {"draws": len(rows), "realism": {k: float(np.mean([r["realism"][k] for r in rows]))
                                                     for k in CODE_TARGETS + DESCRIBED}}
        for table, _ in C.TABLES:
            dj = [r["anatomy"][table]["delta"]["J"][C.RULE_SET]["point"] for r in rows]
            point = real[table]["delta"]["J"][C.RULE_SET]["point"]
            res[key][table] = {"Delta_J": stats(dj), "max": float(np.max(dj)), "real": point,
                               "real above p95": point > float(np.percentile(dj, 95)),
                               "M(W)": stats([r["anatomy"][table]["M"]["W"][C.RULE_SET]["point"] for r in rows]),
                               "Delta_K": stats([r["anatomy"][table]["delta"]["K"][C.RULE_SET]["point"] for r in rows])}
    keys = list(res)
    for table, _ in C.TABLES:
        res[f"{table}: same side at every setting"] = len({res[k][table]["real above p95"] for k in keys}) == 1
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


# --- the command line ---------------------------------------------------------------------------------------------------


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("dir")
    c.add_argument("--workers", type=int, default=8)
    d = sub.add_parser("draw")
    d.add_argument("out")
    d.add_argument("--scenario", choices=tuple(SCENARIOS), default="N0R")
    d.add_argument("--mode", choices=("codes", "calib", "full"), default="full")
    d.add_argument("--calibration", help="the chosen pair (or --pair's) from calibration.json")
    d.add_argument("--pair", help="a step-2 pair's key in place of the chosen one")
    d.add_argument("--draws", type=int, default=200)
    d.add_argument("--start", type=int, default=0)
    d.add_argument("--workers", type=int, default=8)
    d.add_argument("--set", nargs="*", default=[], help="parameter=value overrides")
    r = sub.add_parser("rules")
    r.add_argument("out")
    r.add_argument("--calibration", required=True)
    r.add_argument("--null", nargs="+", required=True)
    r.add_argument("--power", nargs="+", required=True)
    r.add_argument("--real", default=str(REAL))
    nr = sub.add_parser("near")
    nr.add_argument("out")
    nr.add_argument("parts", nargs="+")
    a = p.parse_args()
    if os.environ.get("OMP_NUM_THREADS") != "1":
        print("note: OMP_NUM_THREADS is not 1; workers may compete for cores", flush=True)
    if a.cmd == "calibrate":
        calibrate(a.dir, a.workers)
    elif a.cmd == "draw":
        prm = DEFAULTS | SCENARIOS[a.scenario]
        if a.calibration:
            cal = json.loads(Path(a.calibration).read_text())
            if a.pair:
                setting = next(c["setting"] for c in cal["step2"]["cells"] if c["key"] == a.pair)
            else:
                setting = cal["chosen"]["setting"]
            prm |= {k: float(setting[k]) for k in VARIED}
        for kv in a.set:
            k, v = kv.split("=")
            if k not in prm or k in ("q", "shared"):
                raise SystemExit(f"unknown or fixed parameter {k}")
            prm[k] = float(v)
        jobs = [(a.start + i, a.scenario, prm, a.mode, (prm["kappa"],)) for i in range(a.draws)]
        run_jobs(a.out, jobs, a.workers, f"{a.scenario} {a.mode} {setting_key(prm)}")
    elif a.cmd == "near":
        near(a.out, a.parts)
    else:
        rules(a.out, a.calibration, a.null, a.power, a.real)


if __name__ == "__main__":
    main()
