"""Stage 266: a picture of the two arms' augmentation on synthetic stand-in scans (bank_causal_nofield_fixedpos, never an
ADNI person), so the strengths can be seen before submission. One synthetic subject's T1 and FLAIR, the middle axial
slice: clean, then three draws each of E512's moves, the moderate arm and the strong arm (intensity through
augment266.Augmenter with the recomputed residual, then the trainer's jitter()). The synthetic scans are z-scored
over the brain first, as ADNI's bank stores them. The synthetic volumes are 64^3, ADNI's
96^3, so the shifts are scaled by 64/96 to move the brain by the same share of the box; rotations are unchanged.

  PYTHONPATH=out/burden_feasibility_20261102/causal/stage266:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
      python out/burden_feasibility_20261102/causal/stage266/augment_picture266.py BANK OUT.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import augment266 as A  # noqa: E402
import warm  # noqa: E402

ARMS = {  # label: (shift in ADNI voxels, degrees, intensity settings)
    "E512 (moves only)": (3, 3, {"gamma": 0.0, "bias": 0.0, "blur": 0.0, "noise": 0.0}),
    "moderate": (5, 8, {"gamma": 0.3, "bias": 0.10, "blur": 0.0, "noise": 0.05}),
    "strong": (8, 15, {"gamma": 0.5, "bias": 0.20, "blur": 1.0, "noise": 0.10}),
}
DRAWS, SUBJECT = 3, 0


def main():
    bank, out = Path(sys.argv[1]), Path(sys.argv[2])
    assert Path(warm.__file__).parent.name == "stage266", warm.__file__
    t1 = np.asarray(np.load(bank / "train_t1_04.npy", mmap_mode="r")[SUBJECT], dtype=np.float32)
    fl = np.asarray(np.load(bank / "train_flair.npy", mmap_mode="r")[SUBJECT], dtype=np.float32)
    t1r = np.asarray(np.load(bank / "train_t1_04_res.npy", mmap_mode="r")[SUBJECT], dtype=np.float32)
    flr = np.asarray(np.load(bank / "train_flair_res.npy", mmap_mode="r")[SUBJECT], dtype=np.float32)
    # The synthetic bank is not z-scored over the brain as ADNI's is (adni_bank.py step 4), so its scans are first; the
    # residual z-scores its scan itself, so the stored residual stands.
    t1, fl = (np.where(v != 0, (v - v[v != 0].mean()) / v[v != 0].std(), 0).astype(np.float32) for v in (t1, fl))
    clean = torch.as_tensor(np.stack([np.stack([t1, t1r]), np.stack([fl, flr])]))  # (2, 2, D, H, W): T1 row, FLAIR row
    residual = A.Residual(bank, ("t1_04", "flair"), "cpu")
    edge = clean.shape[-1]
    z = edge // 2
    cols = 1 + DRAWS * len(ARMS)
    fig, axes = plt.subplots(4, cols, figsize=(1.45 * cols, 6.2))
    rng = np.random.default_rng(266)
    panels = [("clean", clean)]
    for label, (shift, degrees, settings) in ARMS.items():
        aug = A.Augmenter(seed=266 + len(panels), device="cpu", residual=residual, **settings)
        for d in range(DRAWS):
            x = aug(clean) if any(settings.values()) else clean
            x = warm.jitter(x, shift * edge / 96, degrees, rng)
            panels.append((label if d == 0 else "", x))
    rows = (("T1 scan", 0, 0), ("T1 residual", 0, 1), ("FLAIR scan", 1, 0), ("FLAIR residual", 1, 1))
    for c, (title, x) in enumerate(panels):
        for r, (name, view, channel) in enumerate(rows):
            ax = axes[r, c]
            img = x[view, channel, :, :, z].numpy().T
            lim = (-2.5, 2.5) if channel == 0 else (-3, 3)
            ax.imshow(img, cmap="gray", vmin=lim[0], vmax=lim[1], origin="lower")
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(name, fontsize=8)
        axes[0, c].set_title(title, fontsize=8, loc="left")
    fig.suptitle("Stage 266: each view's own draw (synthetic stand-in subject; middle slice)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print("wrote", out)


if __name__ == "__main__":
    main()
