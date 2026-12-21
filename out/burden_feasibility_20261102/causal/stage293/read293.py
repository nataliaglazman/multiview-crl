"""Stage 293's reader (rules: causal/stage293/NOTES.md, written 21 Dec 13:56).
  blocks: each E run's 8-unit code per view, by stage 145's per-block reader as stage 275's blocks were read
          (core271.kernel_r2_multi, stage 151's targets): the seven own parts, and burden's value.
  swap:   stage 275's 128-unit codes with the g09 and g10 blocks replaced by Eg09's and Eg10's (the same seed numbers),
          written in the chart format and read by stage 286's reader (read286.one: stage 96's kernel readout).
Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
    python read293.py OUT.json --bundles LABEL=PATH... [--swap-dir DIR] [--jobs 6]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path.insert(0, str(D / "causal" / "stage271"))
sys.path.insert(0, str(D / "causal" / "stage286"))
import core271 as K  # noqa: E402
import read286 as R6  # noqa: E402

BURDEN = K.NAMES.index("burden")
SEEDS = (166, 167, 168, 169, 170)
S275 = D / "causal" / "stage275" / "inputs"
REF = D / "causal" / "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_a100_s6.npz"


def targets():
    t = np.load(K.TARGETS151, allow_pickle=True)
    if [str(x) for x in t["names"]] != list(K.NAMES):
        raise SystemExit("stage 151's target names are not core271's order")
    return t["z"], t["unique"]


def block(label, path):
    z, unique = targets()
    d = np.load(path, allow_pickle=True)
    if not np.allclose(d["z_content"], z, atol=1e-3):  # gate X
        raise SystemExit(f"{label}: rows differ from stage 151's targets")
    row = {"path": str(path), "rows_match": True, "units": int(d["emb_view1"].shape[1]), "own": {}, "burden_value": {}}
    for view, key in zip(K.VIEWS, ("emb_view1", "emb_view2")):
        code = np.asarray(d[key], np.float64)
        row["own"][view] = [float(x) for x in K.kernel_r2_multi(code, unique)]
        row["burden_value"][view] = float(K.kernel_r2_multi(code, z[:, [BURDEN]])[0])
    return label, row


def swap_files(bundles, out_dir):
    """Stage 275's codes with Eg09's and Eg10's blocks in place of its own, per seed; paths by label."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for s in SEEDS:
        if f"eg09_s{s}" not in bundles or f"eg10_s{s}" not in bundles:
            continue
        base = np.load(S275 / f"codes_s{s}.npz", allow_pickle=True)
        blocks = json.loads(str(base["meta"]))["blocks"]
        code = np.stack([base["test_t1"], base["test_flair"]]).astype(np.float32)
        zc = base["test_zc"]
        for parcel in ("g09", "g10"):
            e = np.load(bundles[f"e{parcel}_s{s}"], allow_pickle=True)
            if not np.allclose(e["z_content"], zc[:, K.COLUMNS], atol=1e-5):
                raise SystemExit(f"e{parcel}_s{s}: rows differ from stage 275's codes")
            lo, hi = blocks[parcel]
            code[0][:, lo:hi], code[1][:, lo:hi] = e["emb_view1"], e["emb_view2"]
        path = out_dir / f"swap_s{s}.npz"
        np.savez(path, code_test=code, zc_test=zc,
                 meta=json.dumps({"base": str(S275 / f"codes_s{s}.npz"), "g09": bundles[f"eg09_s{s}"],
                                  "g10": bundles[f"eg10_s{s}"], "units": int(code.shape[2])}))
        paths[f"swap_s{s}"] = path
    return paths


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--bundles", nargs="+", required=True)
    p.add_argument("--swap-dir")
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    bundles = dict(b.split("=", 1) for b in a.bundles)
    rows = Parallel(n_jobs=a.jobs)(delayed(block)(label, path) for label, path in bundles.items())
    report = {"blocks": dict(rows), "swap": {}}
    for label, row in rows:
        lo = [min(row["own"][v][j] for v in K.VIEWS) for j in range(len(K.NAMES))]
        print(f"{label:10s} own parts (lower view) " + " ".join(f"{f} {x:+.2f}" for f, x in zip(K.NAMES, lo))
              + f" | burden value {min(row['burden_value'].values()):+.2f}", flush=True)
    if a.swap_dir:
        paths = swap_files({k: v for k, v in bundles.items() if not k.startswith("f")}, a.swap_dir)
        swapped = Parallel(n_jobs=a.jobs)(delayed(R6.one)(label, str(path), [str(REF)]) for label, path in paths.items())
        report["swap"] = dict(swapped)
        for label, row in swapped:
            print(f"{label:10s} kernel last {row['T1']['kernel'][0]:+.2f}/{row['FLAIR']['kernel'][0]:+.2f} "
                  f"{'complete' if row['complete_kernel'] else 'not complete'} | burden own part (weaker view) "
                  f"{min(row[v]['own_r2']['burden'] for v in K.VIEWS):.2f}", flush=True)
    Path(a.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
