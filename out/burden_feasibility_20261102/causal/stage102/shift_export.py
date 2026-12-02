"""Stage 102 (no training; rules in HANDOFF.md section 6, written 1 Dec before any result): main-bank runs' codes on the
independent-factor bank's test subjects, through the frozen pipeline.

The encoder is as trained (stored gauge). The residual channel is the main bank's own pipeline (its population mask,
mean image, 16 PCA directions and scale, as residual_bank.py builds it) applied to the independent bank's images; the
independent bank's own residuals, fitted to its own population, are not used. Each export is a bundle in
causal_bundle.py's format (emb_view1/2 the T1 / FLAIR codes; z_content the independent factors, z_own the same, no
causal_adj).

    python causal/stage102/shift_export.py RUN=OUT.npz ...
    python causal/stage102/shift_export.py --verify      # the rebuilt pipeline against the main bank's stored residuals
"""

import argparse
import sys
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
D = S.parents[1]
sys.path.insert(0, str(D))
import residual_bank as RB  # noqa: E402

MAIN = D / "bank_causal_nofield_fixedpos"
INDEP = D / "bank_nofield_fixedpos"
CACHE = S / "cache"
K = 16


def pipeline(key):
    """The main bank's residual pipeline for one view: mask, mean, basis and scale, as residual_bank.main builds them."""
    sample = np.asarray(np.load(MAIN / "train_flair.npy", mmap_mode="r")[:200], dtype=np.float32)
    mask = (sample != 0).mean(0) >= 0.5
    data = np.load(MAIN / f"basis_{key}.npz")
    mean, basis = data["mean"], data["basis"][:, :K]
    train = np.load(MAIN / f"train_{key}.npy", mmap_mode="r")
    scale = float(np.std([RB.remove_anatomy(train[i], mask, mean, basis) for i in range(200)]))
    return mask, mean, basis, scale


def residuals(images, mask, mean, basis, scale):
    out = np.zeros((len(images), *mask.shape), dtype=np.float16)
    for i in range(len(images)):
        volume = np.zeros(mask.shape, dtype=np.float32)
        volume[mask] = RB.remove_anatomy(images[i], mask, mean, basis) / scale
        out[i] = volume.astype(np.float16)
    return out


def cached(key):
    """The independent bank's test residuals through the main bank's pipeline, made once."""
    path = CACHE / f"test_{key}_res_main.npy"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        images = np.load(INDEP / f"test_{key}.npy", mmap_mode="r")
        np.save(path, residuals(images, *pipeline(key)))
        print("cached", path, flush=True)
    return np.load(path, mmap_mode="r")


def verify(rows=(0, 1, 500, 999)):
    for key in ("t1_04", "flair"):
        stored = np.load(MAIN / f"test_{key}_res.npy", mmap_mode="r")
        images = np.load(MAIN / f"test_{key}.npy", mmap_mode="r")
        rebuilt = residuals(images[list(rows)], *pipeline(key))
        diff = float(np.abs(rebuilt.astype(np.float32) - np.asarray(stored[list(rows)], dtype=np.float32)).max())
        print(key, "largest difference from the stored residuals", diff)
        if diff > 0.01:
            raise SystemExit(f"{key}: the rebuilt pipeline does not match the main bank's residuals")


def export(pairs):
    import causal_bundle
    import code_audit
    import warm

    device = warm.pick_device()
    test = None
    for pair in pairs:
        run, out = (Path(x) for x in pair.split("=", 1))
        report, model, pool, residual, step = code_audit.load_run(run, device)
        args = report["args"]
        if Path(args["bank"]).name != MAIN.name or args["t1key"] != "t1_04" or not residual or pool is None:
            raise SystemExit(f"{run.name}: not a residual TailCode run on the main bank")
        if test is None:
            test = warm.Bank(str(INDEP), "test", "t1_04", 1000, residual=True)
            test.residuals = (cached("t1_04"), cached("flair"))
        codes = warm.features(model, test, device, pool=pool)["code"]
        extra = {"source_run": str(run), "step": step, "untrained": False, "features": "code",
                 "shift": "independent factors through the main bank's frozen pipeline"}
        rows = causal_bundle.save(out, test, str(INDEP), "t1_04", codes, extra)
        print("SHIFT", out.name, "rows", rows, "units", codes[0].shape[1], "step", step, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pairs", nargs="*", help="RUN=OUT.npz")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.verify:
        verify()
    if a.pairs:
        export(a.pairs)


if __name__ == "__main__":
    main()
