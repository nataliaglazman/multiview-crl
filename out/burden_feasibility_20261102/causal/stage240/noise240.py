"""Stage 240's null simulation (rules in causal/stage240/NOTES.md, written 16 Dec 2026 before this code and before any
result): the margins m_K and m_J and the rules' checks, at the real design, through the scorer's own statistic
(core240.py). Torch-free; no ADNI data; run on the PC.

  python noise240.py draw OUT.json --mode codes|measures|full [--draws 6] [--workers 6] [--scenario N0] [--set k=v]
  python noise240.py margins OUT.json PART.json...       # m_K, m_J, the checks and the realism against stage 188/205

The simulated subjects follow the bank (1,121 training and 431 new subjects for stage 188's split; the readout over
710 training and 272 held-out subjects). Each draw has three seeds of a 20-unit code in two views:
  - latent content: 8 leading directions every seed carries, 12 finer ones the measures also depend on, and 12 others
    shared by the views but unrelated to the measures;
  - each seed carries the leading directions plus 6 seed-specific ones: in N0 drawn from the others (no anatomy in
    the seed-specific directions); in N1 q of them drawn from the finer ones (seed-specific anatomy);
  - each view reads the content with its own noise; each seed maps it through its own mixing and curves (stage 188's
    `mixing` and `harmonics`), plus unit noise, plus a memorised part: a seed-specific fingerprint shared by the views
    on training subjects, fresh noise in each view on new subjects;
  - 253 measures: the leading directions with a decaying spectrum (dense), 1-2 finer directions each (sparse), curves
    and noise; own parts by own_parts.own at k = 5 on the training rows;
  - the image: every latent direction on 64 columns, each view with its own noise (the readable set, as the scorer's).
"""

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

import core240 as C
import memorisation as MEM

N_TRAIN, N_NEW = MEM.N_TRAIN, MEM.N_VAL + MEM.N_TEST
R_TRAIN, R_HELD = 710, 272
UNITS, MEASURES, IMAGE = 20, 253, 64
D_LEAD, D_FINE, D_OTHER, D_MID = 8, 12, 12, 4
CARRY, FP = 6, 6
SEEDS = (0, 1, 2)
BASE_SEED = 240
SIM_SETS = ("heldout", "all")  # the rule's subjects, and all 982 (the amendment's, if the held-out design is short)
DEFAULTS = {
    "view_noise": 0.05,  # each view's reading noise on every latent direction
    "noise": 0.05,  # unit noise
    "curve": 0.3,  # the seeds' curves (stage 188's harmonics of the leading content)
    "fp": 0.18,  # the memorised fingerprint's scale
    "decay": 0.85,  # the leading directions' scale: decay ** j
    "m_lead": 0.85,  # the measures' loadings on the leading directions
    "m_fine": 2.0,  # ... on their 1-2 finer directions
    "m_curve": 0.2,  # ... on curves of the leading directions
    "m_noise_lo": 2.0,  # each measure's noise SD, log-uniform between these
    "m_noise_hi": 5.5,
    "img_noise": 0.3,  # the image's noise per column
    "q": 0,  # N1: finer directions among each seed's 6 seed-specific ones
    "extra": 0.25,  # the finer and the other directions' scale (the leading ones start at 1)
    "mid": 0.5,  # the scale of 4 dense directions no seed carries (the content is wider than the codes)
    "m_mid": 1.0,  # the measures' loadings on them
}
REALISM = {  # C: stage 188 (seeds' range), stage 236 (a_new, s, w on the 431 new subjects), stages 187/205 (held out)
    "cross_seed": (0.86, 0.88), "own_train": (0.572, 0.720), "own_new": (0.127, 0.230), "own_drop": (0.445, 0.489),
    "whole_train": (0.959, 0.966), "whole_new": (0.810, 0.820), "a_new": 0.658262, "s": 0.565616, "w": 0.736744,
    "s_over_w": 0.565616 / 0.736744, "M_whole": 0.186154, "M_own": 0.093520, "readable_whole": 192, "readable_own": 37,
}


def generate(rng, prm):
    """codes (seed -> (training (2, n, 20), new (2, m, 20))), the measures (n, 253) and the image (2, n, 64); rows are
    the training subjects, then the new ones."""
    n = N_TRAIN + N_NEW
    lead = rng.standard_normal((n, D_LEAD)) * prm["decay"] ** np.arange(D_LEAD)
    fine = rng.standard_normal((n, D_FINE)) * prm["extra"]
    other = rng.standard_normal((n, D_OTHER)) * prm["extra"]
    mid = rng.standard_normal((n, D_MID)) * prm["mid"]
    latents = np.hstack([lead, fine, other, mid])
    seen = [latents + prm["view_noise"] * rng.standard_normal(latents.shape) for _ in range(2)]
    q = int(prm["q"])
    codes = {}
    for s in SEEDS:
        extra = np.concatenate([D_LEAD + rng.choice(D_FINE, q, replace=False),
                                D_LEAD + D_FINE + rng.choice(D_OTHER, CARRY - q, replace=False)])
        carried = np.concatenate([np.arange(D_LEAD), extra])
        w, h, f = MEM.mixing(rng, len(carried), UNITS), MEM.mixing(rng, len(MEM.PAIRS), UNITS), MEM.mixing(rng, FP, UNITS)
        u = rng.standard_normal((n, FP))
        views = []
        for v in range(2):
            fp = u.copy()
            fp[N_TRAIN:] = rng.standard_normal((N_NEW, FP))
            views.append(seen[v][:, carried] @ w + prm["curve"] * MEM.harmonics(seen[v][:, :D_LEAD]) @ h
                         + prm["fp"] * fp @ f + prm["noise"] * rng.standard_normal((n, UNITS)))
        z = np.stack(views)
        codes[s] = (z[:, :N_TRAIN], z[:, N_TRAIN:])
    loads_fine = np.zeros((D_FINE, MEASURES))
    for m in range(MEASURES):
        k = int(rng.integers(1, 3))
        loads_fine[rng.choice(D_FINE, k, replace=False), m] = rng.standard_normal(k) * prm["m_fine"]
    sd = np.exp(rng.uniform(np.log(prm["m_noise_lo"]), np.log(prm["m_noise_hi"]), MEASURES))
    x = (lead @ (rng.standard_normal((D_LEAD, MEASURES)) * prm["m_lead"]) + fine @ loads_fine
         + MEM.harmonics(lead) @ (rng.standard_normal((len(MEM.PAIRS), MEASURES)) * prm["m_curve"])
         + mid @ (rng.standard_normal((D_MID, MEASURES)) * prm["m_mid"]) + sd * rng.standard_normal((n, MEASURES)))
    mix = rng.standard_normal((latents.shape[1], IMAGE)) / np.sqrt(latents.shape[1])
    img = np.stack([seen[v] @ mix + prm["img_noise"] * rng.standard_normal((n, IMAGE)) for v in range(2)])
    return codes, x, img


def realism(parts, info):
    """Stage 188's numbers on the simulated seeds (means over seeds): cross-seed share on new subjects, and the own
    and whole parts' cross-view agreement among training and new subjects."""
    out = {"cross_seed": float(np.mean([np.mean(info[s]["cross_seed"]) for s in parts]))}
    for name in ("own", "whole"):
        pairs = [MEM.cross_view(*parts[s][name]) for s in parts]
        out[f"{name}_train"] = float(np.mean([p[0] for p in pairs]))
        out[f"{name}_new"] = float(np.mean([p[1] for p in pairs]))
    out["own_drop"] = out["own_train"] - out["own_new"]
    return out


def agreement_sw(codes):
    """Stage 219's a_new, s and w as stage 236 reads them (seed_stability's a with K', cross-fitted within the new
    subjects, views averaged, the median over ordered pairs) and s / w."""
    import seed_stability as S

    new = {s: codes[s][1] for s in codes}
    n = next(iter(new.values())).shape[1]
    folds = S.fold_list(n)
    vals = {"a_new": [], "s": [], "w": []}
    for i in new:
        per = {}
        for v in range(2):
            targets = [new[j][v] for j in new if j != i] + [new[j][1 - v] for j in new]
            fitted = S.cross_fit(new[i][v], targets, folds, S.READOUTS)
            per[v] = [S.scores(y, p["kernel"])["a"] for y, p in fitted]
        others = [j for j in new if j != i]
        for t, j in enumerate(others):
            vals["a_new"].append(np.mean([per[v][t] for v in range(2)]))
        for t, j in enumerate(new):
            a = np.mean([per[v][len(others) + t] for v in range(2)])
            vals["w" if j == i else "s"].append(a)
    out = {k: float(np.median(v)) for k, v in vals.items()}
    out["s_over_w"] = out["s"] / out["w"]
    return out


def draw(job):
    """One simulated draw: (index, scenario, parameters, mode) -> its numbers."""
    i, scenario, prm, mode = job
    t = time.time()
    rng = np.random.default_rng([BASE_SEED, i, int(prm["q"])])
    codes, x, img = generate(rng, prm)
    out = {"draw": i, "scenario": scenario, "q": int(prm["q"]), "mode": mode}
    whole = {f"W_s{s}": ("whole", UNITS, None, *codes[s]) for s in SEEDS}
    if mode in ("codes", "full"):
        parts, info = C.split(codes, MEM.fold_labels(N_TRAIN))
        out["realism"] = realism(parts, info) | agreement_sw(codes)
    if mode in ("measures", "full"):
        reps = dict(whole)
        groups, contrasts = {"W": list(whole)}, {}
        if mode == "full":
            reps.update(C.derived(parts, own=False))
            groups.update({"S": [f"S_s{s}" for s in SEEDS], "J": ["J"], "J20": ["J20"]})
            contrasts = {"K": ("S", "W"), "J": ("J", "W"), "J20": ("J20", "W")}
        reps["image"] = ("image", IMAGE, None, img[:, :N_TRAIN], img[:, N_TRAIN:])
        rows_tr = np.sort(rng.choice(N_TRAIN, R_TRAIN, replace=False))
        rows_he = np.sort(rng.choice(N_NEW, R_HELD, replace=False))
        out["anatomy"] = C.anatomy(reps, rows_tr, rows_he, x[:N_TRAIN][rows_tr], x[N_TRAIN:][rows_he], groups,
                                   contrasts, log=lambda *_: None, sets=SIM_SETS)
    out["seconds"] = round(time.time() - t, 1)
    return out


def run_draws(out, scenario, prm, mode, draws, workers, start=0):
    jobs = [(start + i, scenario, prm, mode) for i in range(draws)]
    result = {"settings": {"scenario": scenario, "mode": mode, "draws": draws, "start": start, "params": prm,
                           "n_train": N_TRAIN, "n_new": N_NEW, "readout": [R_TRAIN, R_HELD], "units": UNITS,
                           "measures": MEASURES, "latents": [D_LEAD, D_FINE, D_OTHER, D_MID], "carry": CARRY, "fp": FP},
              "draws": []}
    t = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        for r in pool.imap_unordered(draw, jobs):
            result["draws"].append(r)
            Path(out).write_text(json.dumps(result, indent=1))
            print(f"{len(result['draws'])}/{draws} draws ({time.time() - t:.0f} s): {brief(r)}", flush=True)
    print(f"DRAWN {out}", flush=True)


def brief(r):
    bits = []
    if "realism" in r:
        bits.append(" ".join(f"{k} {v:.3f}" for k, v in r["realism"].items()))
    if "anatomy" in r:
        for key, _ in C.TABLES:
            a = r["anatomy"][key]
            bits.append(f"{key}: readable {a['readable']}, M(W) {a['M']['W'][C.RULE_SET]['point']:.3f}"
                        + "".join(f", D_{c} {d[C.RULE_SET]['point']:+.4f}" for c, d in a["delta"].items()))
    return "; ".join(bits)


# --- margins and checks -------------------------------------------------------------------------------------------------


def load_draws(paths):
    rows = []
    for p in paths:
        rows += json.loads(Path(p).read_text())["draws"]
    return rows


def margins(out, paths):
    """m_K and m_J (and J20's) per table and subject set from N0's full draws; the rules' checks under N0 and N1; the
    realism of N0's draws against stage 188's and 205's numbers."""
    rows = [r for r in load_draws(paths) if r["mode"] == "full"]
    null = [r for r in rows if r["scenario"] == "N0"]
    res = {"draws": {f"{sc} q{q}": sum(1 for r in rows if r["scenario"] == sc and r["q"] == q)
                     for sc, q in sorted({(r["scenario"], r["q"]) for r in rows})}, "margins": {}, "checks": {},
           "means": {}, "realism": {}}
    for key in ("heldout", "all"):
        for table, _ in C.TABLES:
            d = lambda c: [r["anatomy"][table]["delta"][c][key]["point"] for r in null]  # noqa: E731
            res["margins"][f"{table} {key}"] = {"m_K": C.margin([-v for v in d("K")]), "m_J": C.margin(d("J")),
                                                "m_J20": C.margin(d("J20"))}
    for (sc, q) in sorted({(r["scenario"], r["q"]) for r in rows}):
        cell = [r for r in rows if r["scenario"] == sc and r["q"] == q]
        for key in ("heldout", "all"):
            for table, _ in C.TABLES:
                m = res["margins"][f"{table} {key}"]
                calls = []
                for r in cell:
                    a = r["anatomy"][table]
                    k = C.verdict_k(a["delta"]["K"][key], m["m_K"])
                    use_j = a["M"]["J"][key]["point"] >= a["M"]["J20"][key]["point"] - C.S_J
                    j = C.verdict_j(a["delta"]["J" if use_j else "J20"][key], m["m_J"] if use_j else m["m_J20"])
                    calls.append((k, j, use_j))
                n = len(calls)
                res["checks"][f"{sc} q{q} {table} {key}"] = {
                    "draws": n,
                    "keeps and adds nothing": sum(k == "keeps" and j == "adds nothing" for k, j, _ in calls) / n,
                    "loses or adds": sum(k == "loses" or j == "adds" for k, j, _ in calls) / n,
                    "loses": sum(k == "loses" for k, _, _ in calls) / n,
                    "adds": sum(j == "adds" for _, j, _ in calls) / n,
                    "S_J passes": sum(u for _, _, u in calls) / n,
                }
                res["means"][f"{sc} q{q} {table} {key}"] = {
                    c: float(np.mean([r["anatomy"][table]["delta"][c][key]["point"] for r in cell]))
                    for c in ("K", "J", "J20")} | {
                    "M(W)": float(np.mean([r["anatomy"][table]["M"]["W"][key]["point"] for r in cell])),
                    "readable": float(np.mean([r["anatomy"][table]["readable"] for r in cell])),
                    "half-width K": float(np.mean([(r["anatomy"][table]["delta"]["K"][key]["hi"]
                                                    - r["anatomy"][table]["delta"]["K"][key]["lo"]) / 2 for r in cell]))}
    for k in ("cross_seed", "own_train", "own_new", "own_drop", "whole_train", "whole_new", "a_new", "s", "w",
              "s_over_w"):
        vals = [r["realism"][k] for r in null if "realism" in r]
        res["realism"][k] = {"simulated": float(np.mean(vals)), "real": REALISM[k]}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw")
    d.add_argument("out")
    d.add_argument("--mode", choices=("codes", "measures", "full"), default="full")
    d.add_argument("--scenario", choices=("N0", "N1"), default="N0")
    d.add_argument("--draws", type=int, default=6)
    d.add_argument("--start", type=int, default=0)
    d.add_argument("--workers", type=int, default=6)
    d.add_argument("--set", nargs="*", default=[], help="parameter=value overrides")
    m = sub.add_parser("margins")
    m.add_argument("out")
    m.add_argument("parts", nargs="+")
    a = p.parse_args()
    if a.cmd == "draw":
        prm = dict(DEFAULTS)
        for kv in a.set:
            k, v = kv.split("=")
            if k not in prm:
                raise SystemExit(f"unknown parameter {k}")
            prm[k] = float(v)
        if a.scenario == "N0" and prm["q"] != 0:
            raise SystemExit("N0 has q = 0")
        if a.scenario == "N1" and not 0 < prm["q"] <= CARRY:
            raise SystemExit(f"N1 needs 0 < q <= {CARRY}")
        if os.environ.get("OMP_NUM_THREADS") != "1":
            print("note: OMP_NUM_THREADS is not 1; workers may compete for cores", flush=True)
        run_draws(a.out, a.scenario, prm, a.mode, a.draws, a.workers, a.start)
    else:
        margins(a.out, a.parts)


if __name__ == "__main__":
    main()
