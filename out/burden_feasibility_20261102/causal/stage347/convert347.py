"""Stage 347 A: stage 74's pool files (code_test, zc_test) as benchmark bundles. The codes are copied unchanged; factors, own parts, graph and
identity come from an existing bundle of the same bank, after every person and factor is found equal (stage 95's chart_bundles.py, adapted).

  python convert347.py OUT.npz=POOL.npz ... --ref BUNDLE.npz
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

COLUMNS = [0, 1, 2, 5, 6, 7, 8]  # the columns of zc_test that bundles keep
IDENTITY = ("content_factor_names", "views", "causal", "factor_digest", "generator_digest", "n_rows", "evaluation_distribution")


def convert(pool, ref, out):
    with np.load(pool, allow_pickle=False) as p, np.load(ref, allow_pickle=False) as r:
        z, zc, codes = r["z_content"], p["zc_test"][:, COLUMNS], p["code_test"]
        assert zc.shape == z.shape == (1000, 7) and np.allclose(zc, z, rtol=0, atol=1e-5), (pool, "other people or factors")
        assert codes.ndim == 3 and codes.shape[:2] == (2, 1000) and np.isfinite(codes).all(), (pool, codes.shape)
        old, gap = json.loads(str(r["meta"])), float(np.abs(zc - z).max())
        meta = {k: old[k] for k in IDENTITY if k in old}
        meta.update(source_run=f"stage 74 ({codes.shape[2]} units)", features="code", pool_file=str(pool), pool_sha256=hashlib.sha256(Path(pool).read_bytes()).hexdigest())
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **{k: r[k] for k in r.files if k not in ("emb_view1", "emb_view2", "meta")}, emb_view1=codes[0], emb_view2=codes[1], meta=json.dumps(meta, indent=2))
        with np.load(out, allow_pickle=False) as b:  # gate A2: the numbers are the pool file's
            assert np.array_equal(b["emb_view1"], codes[0]) and np.array_equal(b["emb_view2"], codes[1]) and np.array_equal(b["z_own"], r["z_own"])
    print(f"BUNDLE {out}: {codes.shape[2]} units, largest factor difference {gap:.1e}, code {codes.dtype}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("pairs", nargs="+")
    a.add_argument("--ref", required=True)
    a = a.parse_args()
    for pair in a.pairs:
        out, pool = pair.split("=")
        convert(pool, a.ref, out)
