"""Stage 286's reader (rules: causal/stage286/NOTES.md, 21 Dec 08:32): stage 96's kernel readout, unchanged, per code
and view, plus each own part's R2 from the same predictions. Also writes the regional codes in the chart format stage
96's measure reads (code_test, zc_test). Run from the repo root with
PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
    python read286.py regional EXPORT_DIR OUT_DIR TAG [--untrained]   # codes_{untrained_}s{seed}.npz -> TAG_s{seed}.npz
    python read286.py read OUT.json --refs BUNDLE --codes LABEL=PATH... [--jobs 12]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV, cross_val_predict

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path.insert(0, str(D))
sys.path.insert(0, str(D / "causal" / "stage96"))
import nonlinear_complete as NC  # noqa: E402
import own_directions as O  # noqa: E402

NAMES = ("brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal")  # stage 96's own-part order
SEEDS = (166, 167, 168, 169, 170)


def regional(export_dir, out_dir, tag, untrained=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in SEEDS:
        d = np.load(Path(export_dir) / f"codes_{'untrained_' if untrained else ''}s{s}.npz", allow_pickle=True)
        meta = json.loads(str(d["meta"]))
        if bool(meta.get("untrained")) != untrained:
            raise SystemExit(f"{export_dir} s{s}: untrained is {meta.get('untrained')}")
        code = np.stack([d["test_t1"], d["test_flair"]]).astype(np.float32)
        np.savez(out_dir / f"{tag}_s{s}.npz", code_test=code, zc_test=d["test_zc"],
                 meta=json.dumps({"source": meta.get("source_run"), "untrained": untrained, "units": code.shape[2]}))
        print(f"{tag}_s{s}: {code.shape}")


def readouts(code, own):
    """NC.readouts' values exactly, and each own part's R2 from the same kernel predictions."""
    code, own = O.standardized(code), O.standardized(own)
    predicted = cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), NC.GRID, cv=3), code, own, cv=O.FOLDS)
    per = 1 - ((own - predicted) ** 2).sum(0) / ((own - own.mean(0)) ** 2).sum(0)
    return {
        "linear": [float(O.explained(code, own)[0][-1]), float(O.explained(code, own[:, NC.PAIR])[0][-1])],
        "kernel": [float(NC.spectrum(own, predicted)[-1]),
                   float(NC.spectrum(own[:, NC.PAIR], predicted[:, NC.PAIR])[-1])],
        "own_r2": {f: float(v) for f, v in zip(NAMES, per)},
    }


def one(label, path, ref_paths):
    refs = [np.load(r, allow_pickle=True) for r in ref_paths]
    t1, flair, own = NC.load(path, refs)
    row = {"path": str(path), "units": int(np.asarray(t1).shape[1])}
    for key, code in zip(NC.VIEWS, (t1, flair)):
        row[key] = readouts(np.asarray(code, np.float64), np.asarray(own, np.float64))
    for kind in ("linear", "kernel"):
        row[f"complete_{kind}"] = all(min(row[v][kind]) >= NC.HOLD for v in NC.VIEWS)
    return label, row


def read(out, refs, codes, jobs):
    pairs = [c.split("=", 1) for c in codes]
    rows = Parallel(n_jobs=jobs)(delayed(one)(label, path, refs) for label, path in pairs)
    report = dict(rows)
    for label, row in rows:
        print(f"{label:10s} {row['units']:4d} units  kernel last {row['T1']['kernel'][0]:+.2f}/{row['FLAIR']['kernel'][0]:+.2f}"
              f" pair {row['T1']['kernel'][1]:+.2f}/{row['FLAIR']['kernel'][1]:+.2f} "
              f"{'complete' if row['complete_kernel'] else 'not complete'} | own parts (weaker view) "
              + " ".join(f"{f} {min(row[v]['own_r2'][f] for v in NC.VIEWS):.2f}" for f in NAMES), flush=True)
    Path(out).write_text(json.dumps(report, indent=1))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="what", required=True)
    g = sub.add_parser("regional")
    g.add_argument("export_dir")
    g.add_argument("out_dir")
    g.add_argument("tag")
    g.add_argument("--untrained", action="store_true")
    r = sub.add_parser("read")
    r.add_argument("out")
    r.add_argument("--refs", nargs="+", required=True)
    r.add_argument("--codes", nargs="+", required=True)
    r.add_argument("--jobs", type=int, default=12)
    a = p.parse_args()
    if a.what == "regional":
        regional(a.export_dir, a.out_dir, a.tag, a.untrained)
    else:
        read(a.out, a.refs, a.codes, a.jobs)


if __name__ == "__main__":
    main()
