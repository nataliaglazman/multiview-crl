"""Tests of stage 326's joined-code reader. Run from the repo root with the stage root and the shim on PYTHONPATH:
    python causal/stage326/test326.py
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage300")]
import read326 as R  # noqa: E402

REFERENCE = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_codebatch_predict0_c10_20k_s66.npz"  # the main bank's own parts


def test_equals_reader300():
    import reader300 as Q

    with np.load(HERE.parent / "stage300" / "codes" / "er_s166.npz") as b:
        code = b["code_test"][0].astype(np.float64)[:, 64:96]
    with np.load(HERE.parent / "stage277" / "bundles" / REFERENCE if (HERE.parent / "stage277" / "bundles" / REFERENCE).exists()
                 else HERE.parent / REFERENCE, allow_pickle=True) as b:
        own = b["z_own"].astype(np.float64)
    want = Q.read(code, own, 8)["blocks"]["own_r2"]
    got = R.read(code, own, [8] * 4)
    gap = max(abs(g - w) for g, w in zip(got, want.values()))
    print(f"four of stage 300's blocks: largest difference from reader300 {gap:.1e}; sulcal {got[-1]:.3f}")
    assert gap < 1e-8


def test_made_up_codes():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1000, 27))
    own = np.column_stack([np.sin(2 * x[:, 13]) + x[:, 14] * x[:, 15], rng.normal(size=1000), x[:, 25]])
    r = R.read(x, own, [11, 8, 8])
    print("made-up code of 11 + 8 + 8 units: a curve in the second block, noise, a line in the third:", np.round(r, 2))
    assert r[0] > 0.3 and r[1] < 0.02 and r[2] > 0.8


def test_gpu_reader():
    """The GPU reader against the CPU one on a made-up code of 11 + 8 + 8 units (a curve, noise, a line, weak parts)."""
    import time

    rng = np.random.default_rng(1)
    x = rng.normal(size=(1000, 27))
    own = np.column_stack([np.sin(2 * x[:, 13]) + x[:, 14] * x[:, 15], rng.normal(size=1000), x[:, 25], x[:, 3] + 1.2 * rng.normal(size=1000)])
    t0 = time.time()
    a = R.read_gpu(x, own, [11, 8, 8])
    t1 = time.time()
    b = R.read(x, own, [11, 8, 8])
    print(f"GPU {np.round(a, 3)} in {t1 - t0:.1f} s, CPU {np.round(b, 3)} in {time.time() - t1:.1f} s, largest difference {np.abs(a - b).max():.1e}")
    assert np.abs(a - b).max() < 1e-7


if __name__ == "__main__":
    globals()[sys.argv[1]]() if len(sys.argv) > 1 else [test_equals_reader300(), test_made_up_codes(), test_gpu_reader()]
