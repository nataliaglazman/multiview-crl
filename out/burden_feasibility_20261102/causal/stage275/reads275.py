"""Stage 275's block reads (rules: causal/stage275/NOTES.md): each parcel's 8-unit block per view and seed reading
each factor's own part (stage 151's targets) with stage 145's C1 readout (core271.kernel_r2_multi), on the 1,000 test
subjects, in stage 271's code_reads.json format (so run271.codes reads it as the truth).
    python reads275.py INPUT_DIR OUT_JSON [--seeds ...] [--tag untrained_] [--jobs 12]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage271"))
import core271 as K  # noqa: E402

KEYS = {"T1": "test_t1", "FLAIR": "test_flair"}


def one(path, view, c):
    d = np.load(path, allow_pickle=True)
    t = np.load(K.TARGETS151, allow_pickle=True)
    if not np.allclose(d["test_zc"][:, K.COLUMNS], t["z"], atol=1e-3):
        raise SystemExit("rows differ from stage 151's targets")
    lo, hi = json.loads(str(d["meta"]))["blocks"][c]
    return view, c, K.kernel_r2_multi(d[KEYS[view]][:, lo:hi].astype(np.float64), t["unique"]).tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[166, 167, 168, 169, 170])
    p.add_argument("--tag", default="")
    p.add_argument("--jobs", type=int, default=12)
    a = p.parse_args()
    out = {}
    for s in a.seeds:
        path = a.inputs / f"codes_{a.tag}s{s}.npz"
        res = Parallel(n_jobs=a.jobs)(delayed(one)(path, v, c) for v in K.VIEWS for c in K.PARCELS)
        for v, c, r in res:
            out.setdefault(str(s), {}).setdefault(c, {})[v] = r
        print("seed", s, "read", flush=True)
    a.out.write_text(json.dumps({"names": K.NAMES, "tag": a.tag, "reads": out}, indent=1))


if __name__ == "__main__":
    main()
