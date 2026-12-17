"""Stage 246's two-arm simulation (rules in causal/stage246/NOTES.md, written 17 Dec 2026 before this code and before
any result): the margins m_A, m_s, m_R and m_M and the rules' checks, at the real design, through the scorers'
statistics (core246.agreement on the new subjects; core240.anatomy on the readout's subjects). Torch-free; no ADNI data;
run on the PC.

  python sim246.py draw OUT.json --scenario null|R|M [--draws 6] [--workers 6] [--start 0]
  python sim246.py margins OUT.json NULL.json [CHECK.json ...]

Stage 240's generator (noise240.py, calibrated to C: s / w .758) with two arms of three seeds on the same simulated
subjects, measures and image. Arm A is N0 (each seed carries the 8 leading directions and 6 of the 12 anatomy-free
ones, drawn per seed). Arm B is N0 too (null); or its seeds share 3 of their 6 extra directions and draw the other 3
from the rest (check R); or they all carry one of the 4 dense measure-bearing directions no N0 seed carries, in place of
one anatomy-free extra (check M; correction 1 in NOTES.md: the first plan, 3 finer directions in common, moved M by only
+.003 to +.011 in a pilot). Scenario "Mfine" keeps that first plan, described only.
"""

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

import core240 as C
import core246 as K
import memorisation as MEM
import noise240 as N
import seed_stability as S

ARMS, REF = ("A", "B"), "A"
BASE_SEED = 246
SCENARIOS = ("null", "R", "M", "Mfine")
SHARED = 3  # check R: extra directions B's seeds share (Mfine: finer directions they carry in common)
MID = 1  # check M: dense measure-bearing directions B's seeds carry in common
BOOT = 300  # resamples of the new subjects per draw (stage 219's simulation; the scorer uses 1,000)


def extras(rng, arm, scenario, common_other, common_fine, common_mid=None):
    """Indices of a seed's 6 extra latent directions."""
    other0 = N.D_LEAD + N.D_FINE
    if arm == "B" and scenario == "R":
        rest = np.setdiff1d(np.arange(N.D_OTHER), common_other)
        return other0 + np.concatenate([common_other, rng.choice(rest, N.CARRY - SHARED, replace=False)])
    if arm == "B" and scenario == "Mfine":
        return np.concatenate([N.D_LEAD + common_fine, other0 + rng.choice(N.D_OTHER, N.CARRY - SHARED, replace=False)])
    if arm == "B" and scenario == "M":
        mid0 = N.D_LEAD + N.D_FINE + N.D_OTHER
        return np.concatenate([mid0 + common_mid, other0 + rng.choice(N.D_OTHER, N.CARRY - MID, replace=False)])
    return other0 + rng.choice(N.D_OTHER, N.CARRY, replace=False)


def generate_two(rng, prm, scenario):
    """codes ("ARM_sSEED" -> (training (2, n, 20), new (2, m, 20))), the measures (n, 253) and the image (2, n, 64),
    as noise240.generate builds them, with two arms of seeds."""
    n = N.N_TRAIN + N.N_NEW
    lead = rng.standard_normal((n, N.D_LEAD)) * prm["decay"] ** np.arange(N.D_LEAD)
    fine = rng.standard_normal((n, N.D_FINE)) * prm["extra"]
    other = rng.standard_normal((n, N.D_OTHER)) * prm["extra"]
    mid = rng.standard_normal((n, N.D_MID)) * prm["mid"]
    latents = np.hstack([lead, fine, other, mid])
    seen = [latents + prm["view_noise"] * rng.standard_normal(latents.shape) for _ in range(2)]
    loads_fine = np.zeros((N.D_FINE, N.MEASURES))
    for m in range(N.MEASURES):
        k = int(rng.integers(1, 3))
        loads_fine[rng.choice(N.D_FINE, k, replace=False), m] = rng.standard_normal(k) * prm["m_fine"]
    sd = np.exp(rng.uniform(np.log(prm["m_noise_lo"]), np.log(prm["m_noise_hi"]), N.MEASURES))
    x = (lead @ (rng.standard_normal((N.D_LEAD, N.MEASURES)) * prm["m_lead"]) + fine @ loads_fine
         + MEM.harmonics(lead) @ (rng.standard_normal((len(MEM.PAIRS), N.MEASURES)) * prm["m_curve"])
         + mid @ (rng.standard_normal((N.D_MID, N.MEASURES)) * prm["m_mid"]) + sd * rng.standard_normal((n, N.MEASURES)))
    mix = rng.standard_normal((latents.shape[1], N.IMAGE)) / np.sqrt(latents.shape[1])
    img = np.stack([seen[v] @ mix + prm["img_noise"] * rng.standard_normal((n, N.IMAGE)) for v in range(2)])
    common_other = rng.choice(N.D_OTHER, SHARED, replace=False)
    common_fine = rng.choice(N.D_FINE, SHARED, replace=False)
    common_mid = rng.choice(N.D_MID, MID, replace=False) if scenario == "M" else None
    codes = {}
    for arm in ARMS:
        for s in N.SEEDS:
            carried = np.concatenate([np.arange(N.D_LEAD), extras(rng, arm, scenario, common_other, common_fine, common_mid)])
            w, h, f = (MEM.mixing(rng, len(carried), N.UNITS), MEM.mixing(rng, len(MEM.PAIRS), N.UNITS),
                       MEM.mixing(rng, N.FP, N.UNITS))
            u = rng.standard_normal((n, N.FP))
            views = []
            for v in range(2):
                fp = u.copy()
                fp[N.N_TRAIN:] = rng.standard_normal((N.N_NEW, N.FP))
                views.append(seen[v][:, carried] @ w + prm["curve"] * MEM.harmonics(seen[v][:, :N.D_LEAD]) @ h
                             + prm["fp"] * fp @ f + prm["noise"] * rng.standard_normal((n, N.UNITS)))
            z = np.stack(views)
            codes[f"{arm}_s{s}"] = (z[:, :N.N_TRAIN], z[:, N.N_TRAIN:])
    return codes, x, img


def draw(job):
    """One draw: (index, scenario) -> rule A's, R's and M's deltas (B minus A), each arm's agreement and M."""
    i, scenario = job
    t = time.time()
    rng = np.random.default_rng([BASE_SEED, i, SCENARIOS.index(scenario)])
    codes, x, img = generate_two(rng, N.DEFAULTS, scenario)
    folds, counts = S.fold_list(N.N_NEW), S.counts_of(N.N_NEW, boot=BOOT)
    ag = K.agreement({k: v[1] for k, v in codes.items()}, ARMS, REF, folds, counts)
    reps = {k: ("whole", N.UNITS, None, *v) for k, v in codes.items()}
    reps["image"] = ("image", N.IMAGE, None, img[:, :N.N_TRAIN], img[:, N.N_TRAIN:])
    rows_tr = np.sort(rng.choice(N.N_TRAIN, N.R_TRAIN, replace=False))
    rows_he = np.sort(rng.choice(N.N_NEW, N.R_HELD, replace=False))
    groups = {arm: [k for k in codes if k.startswith(f"{arm}_")] for arm in ARMS}
    an = C.anatomy(reps, rows_tr, rows_he, x[:N.N_TRAIN][rows_tr], x[N.N_TRAIN:][rows_he], groups, {"M": ("B", "A")},
                   log=lambda *_: None, sets=N.SIM_SETS)
    out = {"draw": i, "scenario": scenario, "deltas": ag["deltas"]["B"],
           "arms": {x_: {k: (v["median"] if "median" in v else v["point"]) for k, v in row.items()
                         if k in ("a_new", "s", "w", "s_over_w")} for x_, row in ag["arms"].items()},
           "M": {key: an[key]["delta"]["M"][C.RULE_SET] for key, _ in C.TABLES},
           "M_arms": {key: {g: an[key]["M"][g][C.RULE_SET]["point"] for g in ARMS} for key, _ in C.TABLES},
           "readable": {key: an[key]["readable"] for key, _ in C.TABLES}, "seconds": round(time.time() - t, 1)}
    return out


def brief(r):
    d = r["deltas"]
    return (f"D_A {d['A']['point']:+.4f} D_s {d['s']['point']:+.4f} D_R {d['R']['point']:+.4f} "
            f"[{d['R']['lo']:+.4f}, {d['R']['hi']:+.4f}]; s/w A {r['arms']['A']['s_over_w']:.3f} "
            f"B {r['arms']['B']['s_over_w']:.3f}; D_M whole {r['M']['whole']['point']:+.4f} own {r['M']['own']['point']:+.4f}; "
            f"M(A) {r['M_arms']['whole']['A']:.3f}/{r['M_arms']['own']['A']:.3f}; {r['seconds']} s")


def run_draws(out, scenario, draws, workers, start=0):
    jobs = [(start + i, scenario) for i in range(draws)]
    result = {"settings": {"scenario": scenario, "draws": draws, "start": start, "params": N.DEFAULTS,
                           "shared": SHARED, "boot": BOOT, "base_seed": BASE_SEED, "n_train": N.N_TRAIN,
                           "n_new": N.N_NEW, "readout": [N.R_TRAIN, N.R_HELD]},
              "draws": []}
    t = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        for r in pool.imap_unordered(draw, jobs):
            result["draws"].append(r)
            Path(out).write_text(json.dumps(result, indent=1))
            print(f"{len(result['draws'])}/{draws} draws ({time.time() - t:.0f} s): {brief(r)}", flush=True)
    print(f"DRAWN {out}", flush=True)


def load(path):
    return json.loads(Path(path).read_text())["draws"]


def realism(null):
    """Arm A's agreement and M against C's (stage 240's REALISM), means over the null draws."""
    a = {k: float(np.mean([d["arms"]["A"][k] for d in null])) for k in ("a_new", "s", "w", "s_over_w")}
    a.update({f"M_{t}": float(np.mean([d["M_arms"][t]["A"] for d in null])) for t in ("whole", "own")})
    a.update({f"readable_{t}": float(np.mean([d["readable"][t] for d in null])) for t in ("whole", "own")})
    target = {k: N.REALISM[k] for k in ("a_new", "s", "w", "s_over_w")}
    target.update({"M_whole": N.REALISM["M_whole"], "M_own": N.REALISM["M_own"],
                   "readable_whole": N.REALISM["readable_whole"], "readable_own": N.REALISM["readable_own"]})
    return {"simulated": a, "C": target}


def margins_cmd(out, null_path, check_paths):
    null = load(null_path)
    report = {"null_draws": len(null), **K.margins(null)}
    m = report["margins"]
    report["null_rates"] = K.rates(null, m)
    report["realism"] = realism(null)
    report["checks"] = {}
    for p in check_paths:
        draws = load(p)
        scen = draws[0]["scenario"]
        rates = K.rates(draws, m)
        if scen == "R":
            rate, need = rates["R"].get("higher", 0.0), "R higher"
        elif scen == "M":
            rate, need = rates["M_whole"].get("more", 0.0), "M (whole) more"
        else:
            continue
        mean = {"D_R": float(np.mean([d["deltas"]["R"]["point"] for d in draws])),
                "D_A": float(np.mean([d["deltas"]["A"]["point"] for d in draws])),
                "D_M_whole": float(np.mean([d["M"]["whole"]["point"] for d in draws])),
                "D_M_own": float(np.mean([d["M"]["own"]["point"] for d in draws]))}
        report["checks"][scen] = {"draws": len(draws), "needs": need, "rate": rate, "passes": rate >= K.POWER,
                                  "rates": rates, "means": mean}
    Path(out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw")
    d.add_argument("out")
    d.add_argument("--scenario", choices=SCENARIOS, default="null")
    d.add_argument("--draws", type=int, default=6)
    d.add_argument("--start", type=int, default=0)
    d.add_argument("--workers", type=int, default=6)
    m = sub.add_parser("margins")
    m.add_argument("out")
    m.add_argument("null")
    m.add_argument("checks", nargs="*")
    a = p.parse_args()
    if a.cmd == "draw":
        if os.environ.get("OMP_NUM_THREADS") != "1":
            print("note: OMP_NUM_THREADS is not 1; workers may compete for cores", flush=True)
        run_draws(a.out, a.scenario, a.draws, a.workers, a.start)
    else:
        margins_cmd(a.out, a.null, a.checks)


if __name__ == "__main__":
    main()
