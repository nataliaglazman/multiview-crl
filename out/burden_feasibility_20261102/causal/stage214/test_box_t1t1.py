"""Stage 214's trainer on stand-ins (no ADNI data; the PC's GPU when present).

1. augment(): the mask is unchanged, voxels outside the box stay 0, and the draws have the rules' spreads.
2. A step back-propagated in 1, 2 or 4 parts gives the same loss and gradient (augmentation off, so the parts draw
   nothing).
3. The toy check (rules; described since amendment A1, the T1-T1 side asserted): a toy bank whose four boxes each hold two latents, one blob drawn in both scans (bright in T1,
   dark in FLAIR) and one drawn only in T1. Stage 213's T1-FLAIR trainer and this stage's T1-T1 trainer are each
   trained on it. Pass: the T1-T1 code reads the T1-only latent at held-out R2 >= .5 in every box and the T1-FLAIR
   code at most .3 in every box, while both read the shared latent at >= .5.
4. Export: T1 codes for every subject of every split, finite; the untrained export is the step-0 network.

    python test_box_t1t1.py OUT_DIR
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage213")]
import box_infonce as B  # noqa: E402  (stage 213's)
import box_t1t1 as T  # noqa: E402
from test_box_infonce import kernel_r2  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SPLITS = ("train", "val", "test")


def test_augment():
    g = torch.Generator().manual_seed(0)
    x = torch.zeros((4000, 2, 6, 6, 6))
    x[:, 1, 1:5, 1:5, 1:5] = 1
    x[:, 0] = 2.0 * x[:, 1]
    y = T.augment(x, g)
    assert torch.equal(y[:, 1], x[:, 1]) and (y[:, 0][x[:, 1] == 0] == 0).all()
    inside = y[:, 0][:, 1:5, 1:5, 1:5].reshape(4000, -1)
    per = inside.mean(1)  # 2a + b + mean noise
    noise = inside - per[:, None]
    assert abs(float(noise.std()) - T.NOISE) < 0.005, float(noise.std())
    want = (4 * T.SCALE ** 2 + T.OFFSET ** 2 + T.NOISE ** 2 / 64) ** 0.5
    assert abs(float(per.mean()) - 2.0) < 0.02 and abs(float(per.std()) - want) < 0.02, (float(per.mean()), float(per.std()))
    print(f"augment: mask unchanged, 0 outside the box; noise spread {float(noise.std()):.3f} (rule {T.NOISE}), "
          f"window level spread {float(per.std()):.3f} (expected {want:.3f})")


def test_chunks():
    torch.manual_seed(0)
    g = (14, 14, 14)
    labels = torch.full(g, -1, dtype=torch.long)
    for b in range(4):
        labels[b * 3:b * 3 + 3, 2:12, 2:12] = b
    centres = torch.from_numpy(B.box_centres(labels.numpy(), 4))
    t1 = torch.randn((10,) + g).half()
    boxes, subj = torch.tensor([3, 0, 2, 1]), torch.arange(8)
    s1, s2 = torch.randint(-1, 2, (4, 8, 3)), torch.randint(-1, 2, (4, 8, 3))
    saved = T.SCALE, T.OFFSET, T.NOISE
    T.SCALE = T.OFFSET = T.NOISE = 0.0
    try:
        grads, losses = [], []
        for chunks in (1, 2, 4):
            torch.manual_seed(1)
            model = T.BoxCodeT1(4, 6, 12)
            scaler = torch.cuda.amp.GradScaler(enabled=False)
            gen = torch.Generator().manual_seed(5)
            losses.append(float(T.step_backward(model, t1, labels, centres, boxes, subj, s1, s2, 12, chunks, False,
                                                scaler, gen)))
            grads.append(torch.cat([q.grad.flatten() for q in model.parameters() if q.grad is not None]))
    finally:
        T.SCALE, T.OFFSET, T.NOISE = saved
    assert np.allclose(losses, losses[0], rtol=1e-6), losses
    rel = [float((gr - grads[0]).norm() / grads[0].norm()) for gr in grads[1:]]
    assert max(rel) < 1e-5, rel
    print(f"chunks: 1, 2 or 4 parts give the same loss and gradient (relative difference {max(rel):.1e})")


def toy_bank(out, n=(192, 64, 64), g=32, seed=3):
    """Four quadrant boxes in a ball. In each box, blob A (radius 2.5 + 0.9 u_shared) sits 4 voxels to one side of the
    box's centre, bright in T1 and dark in FLAIR; blob B (radius 2.5 + 0.9 u_t1) sits 4 voxels to the other side,
    bright in T1 only. Small noise per view; z-scored inside the ball, 0 outside (the bank's format)."""
    rng = np.random.default_rng(seed)
    c = np.indices((g,) * 3) - (g - 1) / 2
    ball = (c ** 2).sum(0) < (g / 2 - 1) ** 2
    labels = np.full((g,) * 3, -1, np.int64)
    quad = (c[0] > 0).astype(int) * 2 + (c[1] > 0).astype(int)
    labels[ball] = quad[ball]
    centres = B.box_centres(labels, 4)
    grid = np.indices((g,) * 3)
    bank = out / "toybank"
    bank.mkdir(parents=True, exist_ok=True)
    latents = {}
    for split, m in zip(SPLITS, n):
        u = rng.standard_normal((m, 4, 2))  # [..., 0] shared, [..., 1] T1 only
        t1 = np.zeros((m,) + (g,) * 3, np.float32)
        fl = np.zeros_like(t1)
        for b in range(4):
            for side, (j, sign) in enumerate(((0, -1), (1, 1))):
                at = centres[b] + np.array([0, 0, 4 * sign])
                r = np.sqrt(((grid - at[:, None, None, None]) ** 2).sum(0))
                blob = (r[None] < (2.5 + 0.9 * u[:, b, j])[:, None, None, None]).astype(np.float32)
                t1 += blob
                if j == 0:
                    fl -= blob
        for x in (t1, fl):
            x += 0.05 * rng.standard_normal(x.shape).astype(np.float32)
            x[:, ~ball] = 0
            mu, sd = x[:, ball].mean(1), x[:, ball].std(1)
            x[:, ball] = (x[:, ball] - mu[:, None]) / sd[:, None]
        np.save(bank / f"{split}_t1.npy", t1.astype(np.float16))
        np.save(bank / f"{split}_flair.npy", fl.astype(np.float16))
        np.save(bank / f"{split}_ids.npy", np.array([f"toy{split}{i:03d}" for i in range(m)], dtype=object),
                allow_pickle=True)
        latents[split] = u
    np.savez(out / "toyparcels.npz", TOY=labels.astype(np.int16))
    return bank, out / "toyparcels.npz", latents


def test_toy(out):
    bank, parcels, latents = toy_bank(out)
    common = ["--seed", "7", "--key", "TOY", "--steps", "800", "--boxes", "4", "--subjects", "32", "--units", "8",
              "--jitter", "1", "--every", "400", "--window", "18", "--device", DEVICE]
    B.main(["train", str(bank), str(parcels), str(out / "run_t1flair")] + common)
    T.main(["train", str(bank), str(parcels), str(out / "run_t1t1")] + common)
    B.main(["export", str(out / "run_t1flair"), str(out / "t1flair.npz"), "--device", DEVICE])
    T.main(["export", str(out / "run_t1t1"), str(out / "t1t1.npz"), "--device", DEVICE])
    T.main(["export", str(out / "run_t1t1"), str(out / "t1t1_untrained.npz"), "--untrained", "--device", DEVICE])
    r2 = {}
    for name in ("t1flair", "t1t1", "t1t1_untrained"):
        e = np.load(out / f"{name}.npz")
        if name.startswith("t1t1"):
            meta = json.loads(str(e["meta"]))
            assert meta["pair"] == "t1-t1" and meta["untrained"] == name.endswith("untrained")
            assert "train_flair" not in e.files
            for split in SPLITS:
                assert e[f"{split}_t1"].shape == (len(latents[split]), 4, 8) and np.isfinite(e[f"{split}_t1"]).all()
        r2[name] = np.array([[kernel_r2(e["train_t1"][:, b], latents["train"][:, b, j], e["test_t1"][:, b],
                                        latents["test"][:, b, j]) for j in (0, 1)] for b in range(4)])
    shared, only = {k: v[:, 0] for k, v in r2.items()}, {k: v[:, 1] for k, v in r2.items()}

    def show(v):
        return ", ".join(f"{x:.2f}" for x in v)

    print(f"toy, held-out R2 per box: T1-T1 code: shared {show(shared['t1t1'])}; T1 only {show(only['t1t1'])}")
    print(f"toy, held-out R2 per box: T1-FLAIR code: shared {show(shared['t1flair'])}; T1 only {show(only['t1flair'])}")
    print(f"toy, held-out R2 per box: random weights: shared {show(shared['t1t1_untrained'])}; T1 only "
          f"{show(only['t1t1_untrained'])}")
    # amendment A1 (15 Dec 07:10): the toy check is described, not a gate; the T1-T1 side is still asserted
    assert only["t1t1"].min() >= 0.5 and shared["t1t1"].min() >= 0.5, (only["t1t1"], shared["t1t1"])
    ok = only["t1flair"].max() <= 0.3 and shared["t1flair"].min() >= 0.5
    print(f"toy check (described since amendment A1): the T1-T1 code keeps both latents; the T1-FLAIR code "
          f"{'drops' if ok else 'lowers but keeps'} the T1-only latent (rule's line .3)")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    test_augment()
    test_chunks()
    test_toy(out)
    print("TEST BOX_T1T1 PASSES")
