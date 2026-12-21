"""Stage 287, null check N (rules in causal/stage287/NOTES.md, written 21 Dec 2026 before this code or any result):
what G and its directions read when two codes hold the same content, at this stage's numbers of people, units and
seeds; a positive control with content only one code holds; and a difference in curvature alone.

    python sim287.py pilot OUT.json --noise 0.3 0.5 0.7            # PC: calibrate the unit noise (one draw each)
    python sim287.py run OUT.json --kind N0|P|curve --draws N [--start S] --noise X
    python sim287.py summary OUT.json PART.json ...                 # m, theta, P's pass, N_curve described

The worlds are stage 281's generator: 1,552 people (the first 1,121 "trained"), 25 latent factors shared by every code
and 25 factors per view (each scan's own content) shared by every code that reads that scan. Every code, seed and view
is a 512-unit draw of random tanh features of the factors (gain 1.5) plus unit noise. One change (the rules): the shared
factors' input scales fall from 1.5 to .3 (geometric), so that a code's top 20 is defined. P: two more shared factors
at input scale 1.5 enter R's codes only. curve: ae512's codes use tanh gain 3. Everything is made up; no ADNI file is
read.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import core287 as C
import seed_stability as S

N, N_TRAIN, LATENT, OWN, UNITS = 1552, 1121, 25, 25, 512
GAIN, GAIN_CURVE = 1.5, 3.0
SCALE_HI, SCALE_LO = 1.5, 0.3
PLANT, PLANT_SCALE = 2, 1.5
TARGET_A, TARGET_TOL = 0.968716, 0.01  # R_stop's median top-20 a over all people (stage 272)
SEED0 = {"N0": 287000, "P": 287500, "curve": 287800, "pilot": 287900}
ARMS = {"R": [f"R_s{s}" for s in C.SEEDS], "A": [f"A_s{s}" for s in C.SEEDS]}


def world(seed, noise, kind="N0"):
    """label -> (views, n, units) for both codes, and the planted factors (P only)."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((N, LATENT)) * np.geomspace(SCALE_HI, SCALE_LO, LATENT)
    own = [rng.standard_normal((N, OWN)) for _ in C.VIEWS]
    extra = rng.standard_normal((N, PLANT)) * PLANT_SCALE if kind == "P" else None
    codes = {}
    for arm, labels in ARMS.items():
        gain = GAIN_CURVE if (kind == "curve" and arm == "A") else GAIN
        for lab in labels:
            views = []
            for v in range(len(C.VIEWS)):
                parts = [z, own[v]] + ([extra] if (extra is not None and arm == "R") else [])
                h = np.column_stack(parts)
                w = rng.standard_normal((h.shape[1], UNITS)) / np.sqrt(h.shape[1])
                b = rng.standard_normal(UNITS)
                views.append(np.tanh(h @ w * gain + b) + noise * rng.standard_normal((N, UNITS)))
            codes[lab] = np.stack(views)
    return codes, extra


def one_draw(seed, noise, kind, counts, folds, readouts=S.READOUTS):
    t0 = time.time()
    codes, extra = world(seed, noise, kind)
    train, new, rows = np.arange(N_TRAIN), np.arange(N_TRAIN, N), np.arange(N)
    tg = C.targets(codes, train, C.K)
    labels = ARMS["R"] + ARMS["A"]
    plan = {p: [t for t in labels if t != p] for p in labels}
    ys, preds = C.cross_fits(codes, plan, tg, folds, readouts)
    a_all = C.view_mean(C.pair_a(ys, preds, rows, C.K))
    a_new = C.view_mean(C.pair_a(ys, preds, new, C.K))
    out = {"seed": seed, "kind": kind, "noise": noise}
    for arm, other in (("R", "A"), ("A", "R")):
        g, n_own, n_cross = C.g_point(a_new, ARMS[arm], ARMS[other])
        boots = C.g_boot(ys, preds, new, counts, ARMS[arm], ARMS[other], C.K)
        out[f"G_{arm}"] = C.g_summary(g, boots)
        out[f"pairs_{arm}"] = [n_own, n_cross]
        own_all = [x for (p, t), x in a_all.items() if t in ARMS[arm] and p in ARMS[arm]]
        cross_all = [x for (p, t), x in a_all.items() if t in ARMS[arm] and p in ARMS[other]]
        out[f"a_all_{arm}"] = {"own": float(np.median(own_all)), "cross": float(np.median(cross_all))}
        out[f"G_all_{arm}"] = float(np.median(own_all) - np.median(cross_all))
    cases = C.all_directions(ys, preds, {"R": ARMS["R"], "A": ARMS["A"]}, train, new, C.K)
    out["cases"] = {f"{arm}|{t}|{v}": {"G": [float(x) for x in c["G"]], "eig": [float(x) for x in c["eig"]],
                                       "r2_rep": [float(x) for x in c["r2_rep"]],
                                       "r2_other": [float(x) for x in c["r2_other"]], "trace_G": c["trace_G"]}
                    for (arm, t, v), c in cases.items()}
    if extra is not None:
        rec = []
        for v in range(len(C.VIEWS)):
            cons = C.consensus(cases, "R", ARMS["R"], v, new)
            rec.append(float(np.mean(C.canonical(cons["part"][new, :PLANT], extra[new]))))
        out["recovery"] = rec
    out["seconds"] = round(time.time() - t0, 1)
    return out


def pilot(path, noises, readouts=S.READOUTS):
    folds = S.fold_list(N)
    counts = S.counts_of(N - N_TRAIN, C.BOOT, C.BOOT_SEED)
    out = []
    for i, noise in enumerate(noises):
        d = one_draw(SEED0["pilot"] + i, noise, "N0", counts, folds, readouts)
        out.append({k: d[k] for k in ("noise", "a_all_R", "a_all_A", "G_R", "G_A", "seconds")})
        print(json.dumps(out[-1]), flush=True)
        Path(path).write_text(json.dumps(out, indent=1))


def run(path, kind, draws, start, noise):
    folds = S.fold_list(N)
    counts = S.counts_of(N - N_TRAIN, C.BOOT, C.BOOT_SEED)
    out = []
    for d in range(start, start + draws):
        res = one_draw(SEED0[kind] + d, noise, kind, counts, folds)
        out.append(res)
        print(f"{kind} draw {d}: G_R {res['G_R']['G']:+.4f} G_A {res['G_A']['G']:+.4f} "
              f"a_all R {res['a_all_R']['own']:.4f} {res['seconds']} s", flush=True)
        Path(path).write_text(json.dumps(out))


def case_max(d, arm):
    return [max(c["G"]) for key, c in d["cases"].items() if key.startswith(arm + "|")]


def case_counts(d, arm, theta):
    return [C.count(c["G"], theta) for key, c in d["cases"].items() if key.startswith(arm + "|")]


def summary(path, parts):
    draws = [d for p in parts for d in json.loads(Path(p).read_text())]
    by = {k: [d for d in draws if d["kind"] == k] for k in ("N0", "P", "curve")}
    n0 = by["N0"]
    out = {"draws": {k: len(v) for k, v in by.items()}}
    if not n0:
        raise SystemExit("no N0 draws")
    null_g = [d["G_R"]["G"] for d in n0] + [d["G_A"]["G"] for d in n0]
    null_max = [x for d in n0 for arm in ("R", "A") for x in case_max(d, arm)]
    m, theta = C.margin(null_g), C.theta_of(null_max)
    out.update({"m": m, "theta": theta, "null_g_p95": float(np.percentile(np.abs(null_g), 95)),
                "null_max_p95": float(np.percentile(null_max, 95)), "null_g_sd": float(np.std(null_g)),
                "null_a_all_R": float(np.median([d["a_all_R"]["own"] for d in n0])),
                "null_false_n": {arm: float(np.mean([C.n_of(case_counts(d, arm, theta)) >= 1 for d in n0]))
                                 for arm in ("R", "A")},
                "null_words": {arm: {w: sum(C.rule_u(d[f"G_{arm}"]["G"], d[f"G_{arm}"]["lo"], d[f"G_{arm}"]["hi"], m)
                                            == w for d in n0)
                                     for w in ("holds", "no difference", "other predicts better", "unresolved")}
                               for arm in ("R", "A")}})
    if by["P"]:
        p = by["P"]
        holds = [C.rule_u(d["G_R"]["G"], d["G_R"]["lo"], d["G_R"]["hi"], m) == "holds" for d in p]
        found = [C.n_of(case_counts(d, "R", theta)) >= 1 for d in p]
        rec = [min(d["recovery"]) >= 0.7 for d in p]
        quiet = [C.rule_u(d["G_A"]["G"], d["G_A"]["lo"], d["G_A"]["hi"], m) == "no difference" for d in p]
        checks = {"holds": float(np.mean(holds)), "n_C>=1": float(np.mean(found)), "recovery": float(np.mean(rec)),
                  "G_A no difference": float(np.mean(quiet))}
        out["P"] = {"checks": checks, "passes": all(v >= 0.8 for v in checks.values()),
                    "G_R": float(np.median([d["G_R"]["G"] for d in p])),
                    "G_A": float(np.median([d["G_A"]["G"] for d in p])),
                    "n_C": float(np.median([C.n_of(case_counts(d, "R", theta)) for d in p])),
                    "recovery": float(np.median([np.mean(d["recovery"]) for d in p]))}
    if by["curve"]:
        c = by["curve"]
        out["curve"] = {"G_R": float(np.median([d["G_R"]["G"] for d in c])),
                        "G_A": float(np.median([d["G_A"]["G"] for d in c])),
                        "G_R_range": [float(min(d["G_R"]["G"] for d in c)), float(max(d["G_R"]["G"] for d in c))],
                        "G_A_range": [float(min(d["G_A"]["G"] for d in c)), float(max(d["G_A"]["G"] for d in c))],
                        "n_C": float(np.median([C.n_of(case_counts(d, "R", theta)) for d in c])),
                        "n_A": float(np.median([C.n_of(case_counts(d, "A", theta)) for d in c]))}
    out["seconds_per_draw"] = float(np.median([d["seconds"] for d in draws]))
    Path(path).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pilot")
    a.add_argument("out")
    a.add_argument("--noise", type=float, nargs="+", required=True)
    b = sub.add_parser("run")
    b.add_argument("out")
    b.add_argument("--kind", choices=("N0", "P", "curve"), required=True)
    b.add_argument("--draws", type=int, required=True)
    b.add_argument("--start", type=int, default=0)
    b.add_argument("--noise", type=float, required=True)
    c = sub.add_parser("summary")
    c.add_argument("out")
    c.add_argument("parts", nargs="+")
    a = p.parse_args()
    if a.cmd == "pilot":
        pilot(a.out, a.noise)
    elif a.cmd == "run":
        run(a.out, a.kind, a.draws, a.start, a.noise)
    else:
        summary(a.out, a.parts)


if __name__ == "__main__":
    main()
