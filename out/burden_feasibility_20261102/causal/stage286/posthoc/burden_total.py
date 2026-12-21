"""Stage 286 post hoc (21 Dec, after the early read; described, no rule): why does stage 275's regional code read
burden's own part so low? The lesion sits at a fixed site in parcel g10, at the edge of g09 (bank.py FIXED_CENTRE).
Stage 96's kernel readout (as read286.py, one target at a time) and a linear map read burden's value and its own part
from g09's block, g10's block, the two together and the whole regional code, per seed and view; E10 beside.
Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
    python out/burden_feasibility_20261102/causal/stage286/posthoc/burden_total.py OUT_JSON [--jobs 6]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, cross_val_predict

HERE = Path(__file__).resolve().parent
D = HERE.parents[2]
sys.path.insert(0, str(D))
sys.path.insert(0, str(D / "causal" / "stage96"))
import nonlinear_complete as NC  # noqa: E402
import own_directions as O  # noqa: E402

BURDEN = 2  # burden's index among the seven factors (stage 96's order)
SEEDS = (166, 167, 168, 169, 170)
E10 = [D / "causal" / f"ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_codebatch_predict0_c10_20k_s{s}.npz"
       for s in range(66, 76)]
REF = D / "causal" / "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_a100_s6.npz"


def r2(x, y):
    x = O.standardized(np.asarray(x, np.float64))
    y = np.asarray(y, np.float64)
    y = (y - y.mean()) / y.std()
    score = lambda p: float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    kernel = cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), NC.GRID, cv=3), x, y, cv=O.FOLDS)
    linear = cross_val_predict(LinearRegression(), x, y, cv=O.FOLDS)
    return {"kernel": score(kernel), "linear": score(linear)}


def one(label, part, view, x, value, own):
    return label, part, view, {"value": r2(x, value), "own": r2(x, own)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    refs = [np.load(REF, allow_pickle=True)]
    tasks = []
    for s in SEEDS:
        meta = json.loads(str(np.load(D / "causal" / "stage275" / "inputs" / f"codes_s{s}.npz", allow_pickle=True)["meta"]))
        blocks = meta["blocks"]
        path = HERE.parent / "codes" / f"r275_s{s}.npz"
        t1, flair, own = NC.load(path, refs)
        value = refs[0]["z_content"][:, BURDEN]
        sets = {"g09": slice(*blocks["g09"]), "g10": slice(*blocks["g10"]),
                "g09+g10": slice(blocks["g09"][0], blocks["g10"][1]), "whole": slice(0, 128)}
        assert blocks["g10"][0] == blocks["g09"][1]
        for part, cut in sets.items():
            for view, code in zip(NC.VIEWS, (t1, flair)):
                tasks.append((f"r275_s{s}", part, view, code[:, cut], value, own[:, BURDEN]))
    for path in E10:
        t1, flair, own = NC.load(path, refs)
        d = np.load(path, allow_pickle=True)
        value = d["z_content"][:, BURDEN]
        label = "g10_s" + path.stem.rsplit("_s", 1)[1]
        for view, code in zip(NC.VIEWS, (t1, flair)):
            tasks.append((label, "whole", view, code, value, own[:, BURDEN]))
    rows = Parallel(n_jobs=a.jobs)(delayed(one)(*t) for t in tasks)
    report = {}
    for label, part, view, r in rows:
        report.setdefault(label, {}).setdefault(part, {})[view] = r
    Path(a.out).write_text(json.dumps(report, indent=1))
    for label, parts in report.items():
        for part, views in parts.items():
            lo = {t: {k: min(views[v][t][k] for v in NC.VIEWS) for k in ("kernel", "linear")} for t in ("value", "own")}
            print(f"{label:10s} {part:8s} burden value kernel {lo['value']['kernel']:+.2f} linear {lo['value']['linear']:+.2f}"
                  f" | own part kernel {lo['own']['kernel']:+.2f} linear {lo['own']['linear']:+.2f}  (weaker view)")


if __name__ == "__main__":
    main()
