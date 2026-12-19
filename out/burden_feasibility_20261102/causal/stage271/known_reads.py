"""Known before the rules (19 Dec): what each stage 171 block holds. Each parcel's 8-unit block, per view and seed
(trained at 40,000 steps), reading each factor's unique part (stage 151's targets) with stage 145's C1 readout
(core271.kernel_r2_multi). Labels only describe; no head or intersection is involved.

    python known_reads.py OUT_JSON [--jobs 12]
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core271 as K

EXPORTS = HERE.parent / "stage171" / "exports"
SEEDS = (166, 167, 168, 169, 170)
EMB = {"T1": "emb_view1", "FLAIR": "emb_view2"}


def one(seed, view, c, kind="trained"):
    d = np.load(EXPORTS / f"untied_s{seed}_{kind}.npz", allow_pickle=True)
    u = np.load(K.TARGETS151, allow_pickle=True)["unique"]
    if not np.allclose(d["z_content"], np.load(K.TARGETS151, allow_pickle=True)["z"], atol=1e-3):
        raise SystemExit("rows differ")
    meta = json.loads(str(d["meta"]))
    lo, hi = meta["blocks"][c]
    return seed, view, c, K.kernel_r2_multi(d[EMB[view]][:, lo:hi].astype(np.float64), u).tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--kind", default="trained")
    a = p.parse_args()
    jobs = [(s, v, c) for s in SEEDS for v in K.VIEWS for c in K.PARCELS]
    res = Parallel(n_jobs=a.jobs)(delayed(one)(s, v, c, a.kind) for s, v, c in jobs)
    out = {}
    for s, v, c, r in res:
        out.setdefault(str(s), {}).setdefault(c, {})[v] = r
    a.out.write_text(json.dumps({"names": K.NAMES, "kind": a.kind, "reads": out}, indent=1))


if __name__ == "__main__":
    main()
