"""Stage 286 post hoc (plan: NOTES.md, 22 Dec 07:20, before running; described, no rule, no training).
C's regional codes with only g09's block changed: does random batching on g09 alone repair stage 275's code, and why does
stage 285's whole code read the ventricle below its own g09 block? Three readers per code and view: stage 286's
(read286.readouts), the per-block one (core271.kernel_r2_multi: a setting per part), a ridge line per part.
Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
    python out/burden_feasibility_20261102/causal/stage286/posthoc/g09_swap.py OUT_JSON [--jobs 8]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict

HERE = Path(__file__).resolve().parent
CAUSAL = HERE.parents[1]
sys.path.insert(0, str(CAUSAL / "stage271"))
sys.path.insert(0, str(CAUSAL / "stage286"))
import core271 as K  # noqa: E402
import read286 as R6  # noqa: E402

SEEDS = (166, 167, 168, 169, 170)
REF = CAUSAL / "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_a100_s6.npz"
EG09 = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_g09_nb1999_codebatch_predict0_c8_20k_s{}.npz"
WHOLE = ("R", "R285", "R+g09 random", "R+g09 E", "R285+g09 stalled")
ALONE = ("g09 stalled", "g09 random", "g09 E")


def regional(stage, seed):
    d = np.load(CAUSAL / f"stage{stage}" / "inputs" / f"codes_s{seed}.npz", allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    want = f"_s{seed}"
    if meta["untrained"] or meta["step"] != 40000 or not meta["source_run"].endswith(want):
        raise SystemExit(f"stage {stage} s{seed}: not the trained step-40,000 run")
    if ("nb1999" in meta["source_run"]) != (stage == 285):
        raise SystemExit(f"stage {stage} s{seed}: {meta['source_run']}")
    return np.stack([d["test_t1"], d["test_flair"]]).astype(np.float64), d["test_zc"], meta["blocks"]["g09"]


def codes(seed, z):
    r, zr, (lo, hi) = regional(275, seed)
    n, zn, cut = regional(285, seed)
    e = np.load(CAUSAL / "stage293" / "bundles" / EG09.format(seed), allow_pickle=True)
    assert [lo, hi] == list(cut) == [72, 80]
    for rows in (zr[:, K.COLUMNS], zn[:, K.COLUMNS], e["z_content"]):
        if not np.allclose(rows, z, atol=1e-5):
            raise SystemExit(f"s{seed}: rows differ from the reference bundle")
    g09 = {"stalled": r[:, :, lo:hi], "random": n[:, :, lo:hi],
           "E": np.stack([e["emb_view1"], e["emb_view2"]]).astype(np.float64)}
    if len({v.shape for v in g09.values()}) != 1:
        raise SystemExit(f"s{seed}: block shapes {[v.shape for v in g09.values()]}")

    def put(base, block):
        out = base.copy()
        out[:, :, lo:hi] = g09[block]
        return out

    return {"R": r, "R285": n, "R+g09 random": put(r, "random"), "R+g09 E": put(r, "E"),
            "R285+g09 stalled": put(n, "stalled"), **{f"g09 {k}": v for k, v in g09.items()}}


def one(label, seed, view, code, own):
    row = R6.readouts(code, own)
    row["per_part"] = dict(zip(R6.NAMES, (float(v) for v in K.kernel_r2_multi(code, own))))
    x, y = R6.O.standardized(code), R6.O.standardized(own)
    p = cross_val_predict(RidgeCV(alphas=np.logspace(-3, 4, 15)), x, y, cv=R6.O.FOLDS)
    row["ridge"] = dict(zip(R6.NAMES, (float(v) for v in 1 - ((y - p) ** 2).mean(0) / y.var(0))))
    return label, seed, view, row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    assert tuple(K.NAMES) == tuple(R6.NAMES)
    ref = np.load(REF, allow_pickle=True)
    own = np.asarray(ref["z_own"], np.float64)
    unique = np.load(K.TARGETS151, allow_pickle=True)["unique"]
    same = [float(np.corrcoef(own[:, j], unique[:, j])[0, 1]) for j in range(7)]
    print("own parts, stage 286's targets against the per-block reader's: r " + " ".join(f"{r:.3f}" for r in same))
    tasks = [(label, s, v, code[i], own) for s in SEEDS for label, code in codes(s, ref["z_content"]).items()
             for i, v in enumerate(R6.NC.VIEWS)]
    report = {}
    for label, s, v, row in Parallel(n_jobs=a.jobs)(delayed(one)(*t) for t in tasks):
        report.setdefault(label, {}).setdefault(str(s), {})[v] = row

    kept = json.loads((HERE.parent / "run" / "reads.json").read_text())
    worst = max(abs(report[label][str(s)][v]["own_r2"][f] - kept[f"{key}_s{s}"][v]["own_r2"][f])
                for label, key in (("R", "r275"), ("R285", "r285")) for s in SEEDS for v in R6.NC.VIEWS for f in R6.NAMES)
    print(f"check: R and R285 against run/reads.json, largest difference {worst:.1e}"
          f" ({'equal' if worst < 1e-9 else 'DIFFERS'})")
    low = lambda label, s, reader, f: min(report[label][str(s)][v][reader][f] for v in R6.NC.VIEWS)
    for reader, name in (("own_r2", "stage 286's reader (one setting for the seven parts)"),
                         ("per_part", "the per-block reader (a setting per part)"), ("ridge", "a ridge line per part")):
        print(f"\n{name}: own parts, weaker view, median of 5 seeds (lowest-highest)")
        for label in WHOLE + ALONE:
            cells = []
            for f in R6.NAMES:
                x = sorted(low(label, s, reader, f) for s in SEEDS)
                cells.append(f"{f} {x[2]:+.3f} ({x[0]:+.2f}-{x[4]:+.2f})")
            held = ""
            if reader == "own_r2" and label in WHOLE:
                for kind in ("kernel", "linear"):
                    k = sum(all(min(report[label][str(s)][v][kind]) >= R6.NC.HOLD for v in R6.NC.VIEWS) for s in SEEDS)
                    held += f" | complete {kind} {k} of 5"
            print(f"  {label:17s} " + "  ".join(cells) + held)
    print("\nby seed, stage 286's reader, weaker view (166-170):")
    for f in ("ventricle", "burden", "sulcal"):
        for label in WHOLE + ALONE:
            print(f"  {f:9s} {label:17s} " + " ".join(f"{low(label, s, 'own_r2', f):+.3f}" for s in SEEDS))
    Path(a.out).write_text(json.dumps({"targets_r": same, "check": worst, "reads": report}, indent=1))


if __name__ == "__main__":
    main()
