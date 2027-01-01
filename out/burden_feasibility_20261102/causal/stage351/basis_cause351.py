"""Why the basis gate fails: is the PCA step repeatable on scans that did not change? No training, writes only to a
temporary folder. (1) How the saved and remade bank H bases differ, direction by direction and as a space. (2) The same
step on the MAIN bank, whose scans were never deleted, against its saved basis; and twice on the rebuilt H."""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(D))
import residual  # noqa: E402

OLD, NEW, MAIN = (D / f"bank_causal_nofield_fixedpos{x}" for x in ("_s283h", "_s283h_s351", ""))


def compare(title, a, b):
    A, B = a["basis"], b["basis"]
    cos = np.abs((A * B).sum(0))
    print(f"{title}: mean equal {np.array_equal(a['mean'], b['mean'])}, basis equal {np.array_equal(A, B)}")
    for k in (16, 64):
        s = np.linalg.svd(A[:, :k].T @ B[:, :k], compute_uv=False)
        print(f"   first {k}: direction by direction, lowest |cos| {cos[:k].min():.7f}; as a space, lowest cosine {s.min():.7f}")


def remake(bank, key):
    sample = np.asarray(np.load(bank / "train_flair.npy", mmap_mode="r")[:200], dtype=np.float32)
    mask = (sample != 0).mean(0) >= 0.5
    out = Path(tempfile.mkdtemp(prefix="basis351_"))
    try:
        residual.fit_basis(str(bank), key, mask, str(out))
        z = np.load(out / f"basis_{key}.npz")
        return {k: z[k] for k in z.files}
    finally:
        shutil.rmtree(out)


for key in ("t1_04", "flair"):
    compare(f"H saved against H rebuilt, {key}", np.load(OLD / f"basis_{key}.npz"), np.load(NEW / f"basis_{key}.npz"))
    compare(f"MAIN bank saved against the step run again on its own untouched scans, {key}", np.load(MAIN / f"basis_{key}.npz"), remake(MAIN, key))
    compare(f"H rebuilt against the step run again on it, {key}", np.load(NEW / f"basis_{key}.npz"), remake(NEW, key))
