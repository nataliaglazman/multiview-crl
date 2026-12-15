"""Stage 213's trainer on stand-ins (no ADNI data; the PC's GPU when present).

1. windows(): each window equals a direct cut (numpy) under shifts, at the grid's edge, with other boxes' voxels
   zeroed and the box's mask as the second channel.
2. infonce(): equals warm.py's hard_negative_infonce at concentration 0 with its cosine (the recipe's loss), box by box;
   a step back-propagated in 1, 2 or 4 parts gives the same loss and gradient.
3. A toy bank: four boxes, each holding one latent shared by the two views (a blob's size, drawn bright in T1 and dark
   in FLAIR, with independent noise). Training raises the val split's cross-view top-1 well above chance and above the
   random-weight network's, and the trained T1 code predicts every box's latent on the test split (kernel ridge fitted
   on the training split), better on average than the random-weight twin's code.
4. Export: every subject of every split, both views, finite; the untrained export is the step-0 network.

    python test_box_infonce.py OUT_DIR
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1]), str(HERE.parents[3])]  # warm.py, and the repo for its imports
import box_infonce as B  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def test_windows():
    rng = np.random.default_rng(0)
    g = (12, 11, 10)
    labels = np.full(g, -1, np.int64)
    labels[1:6, 1:8, 1:9] = 0
    labels[6:11, 2:10, 0:7] = 1
    vol = rng.standard_normal((3,) + g).astype(np.float16)
    centres = B.box_centres(labels, 2)
    boxes, subjects = np.array([1, 0]), np.array([2, 0])
    shifts = rng.integers(-4, 5, (2, 2, 3))
    shifts[0, 0] = (5, -6, 4)  # pushes the window over the grid's edge
    size = 9
    got = B.windows(torch.from_numpy(vol), torch.from_numpy(labels), torch.from_numpy(centres),
                    torch.from_numpy(boxes), torch.from_numpy(subjects), torch.from_numpy(shifts), size).numpy()
    off = np.arange(size) - size // 2
    for i, b in enumerate(boxes):
        for j, s in enumerate(subjects):
            want_v = np.zeros((size,) * 3, np.float32)
            want_m = np.zeros((size,) * 3, np.float32)
            c = centres[b] + shifts[i, j]
            for a, x in enumerate(c[0] + off):
                for bb, y in enumerate(c[1] + off):
                    for cc, z in enumerate(c[2] + off):
                        if 0 <= x < g[0] and 0 <= y < g[1] and 0 <= z < g[2] and labels[x, y, z] == b:
                            want_v[a, bb, cc] = vol[s, x, y, z]
                            want_m[a, bb, cc] = 1
            w = got[i * len(subjects) + j]
            assert np.array_equal(w[1], want_m) and np.allclose(w[0], want_v), (b, s)
    assert got[0, 1].sum() < (labels == 1).sum()  # the edge shift cut part of box 1 away
    print("windows: equal a direct cut under shifts, at the grid's edge, other boxes zeroed, mask as channel 2")


def test_infonce():
    import warm

    torch.manual_seed(0)
    z1, z2 = torch.randn(3, 16, 8, dtype=torch.float64), torch.randn(3, 16, 8, dtype=torch.float64)
    z2[1] = z1[1] + 0.1 * torch.randn(16, 8, dtype=torch.float64)  # one box with agreeing views
    loss, per = B.infonce(z1, z2)
    sim = torch.nn.CosineSimilarity(dim=-1)
    ref = [float(warm.hard_negative_infonce(torch.cat([z1[k], z2[k]]), 8, 0.1, 0.0, sim)) for k in range(3)]
    assert np.allclose(per.numpy(), ref, atol=1e-10), (per, ref)
    assert np.isclose(float(loss), np.mean(ref)) and ref[1] < min(ref[0], ref[2])
    print(f"infonce: equals warm.py's recipe loss box by box (largest difference "
          f"{np.abs(per.numpy() - ref).max():.1e})")


def test_chunks():
    torch.manual_seed(0)
    g = (14, 14, 14)
    labels = torch.full(g, -1, dtype=torch.long)
    for b in range(4):
        labels[b * 3:b * 3 + 3, 2:12, 2:12] = b
    centres = torch.from_numpy(B.box_centres(labels.numpy(), 4))
    t1, fl = torch.randn((10,) + g).half(), torch.randn((10,) + g).half()
    boxes, subj = torch.tensor([3, 0, 2, 1]), torch.arange(8)
    s1, s2 = torch.randint(-1, 2, (4, 8, 3)), torch.randint(-1, 2, (4, 8, 3))
    grads, losses = [], []
    for chunks in (1, 2, 4):
        torch.manual_seed(1)
        model = B.BoxCode(4, 6, 12)
        scaler = torch.cuda.amp.GradScaler(enabled=False)
        losses.append(float(B.step_backward(model, t1, fl, labels, centres, boxes, subj, s1, s2, 12, chunks, False,
                                            scaler)))
        grads.append(torch.cat([q.grad.flatten() for q in model.parameters() if q.grad is not None]))
    assert np.allclose(losses, losses[0], rtol=1e-6), losses
    rel = [float((gr - grads[0]).norm() / grads[0].norm()) for gr in grads[1:]]
    assert max(rel) < 1e-5, rel  # float32 sums in another order
    print(f"chunks: a step in 1, 2 or 4 parts gives the same loss and gradient (relative difference "
          f"{max(rel):.1e}, float32 rounding)")


def toy_bank(out, n=(192, 64, 64), g=32, seed=1):
    """Four quadrant boxes in a ball; each box's blob radius is 2.5 + 0.9 u (u ~ N(0, 1) per subject and box), bright
    in T1, dark in FLAIR, each view with its own noise; z-scored inside the ball, 0 outside (the bank's format)."""
    rng = np.random.default_rng(seed)
    c = np.indices((g,) * 3) - (g - 1) / 2
    ball = (c ** 2).sum(0) < (g / 2 - 1) ** 2
    labels = np.full((g,) * 3, -1, np.int64)
    quad = (c[0] > 0).astype(int) * 2 + (c[1] > 0).astype(int)
    labels[ball] = quad[ball]
    centres = B.box_centres(labels, 4)
    bank = out / "toybank"
    bank.mkdir(parents=True, exist_ok=True)
    latents = {}
    for split, m in zip(B.SPLITS, n):
        u = rng.standard_normal((m, 4))
        t1 = np.zeros((m,) + (g,) * 3, np.float32)
        fl = np.zeros_like(t1)
        for b in range(4):
            r = np.sqrt(((np.indices((g,) * 3) - centres[b][:, None, None, None]) ** 2).sum(0))
            blob = (r[None] < (2.5 + 0.9 * u[:, b])[:, None, None, None]).astype(np.float32)
            t1 += blob
            fl -= blob
        for x in (t1, fl):
            x += 0.4 * rng.standard_normal(x.shape).astype(np.float32)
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


def kernel_r2(train_x, train_y, test_x, test_y):
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(train_x)
    m = GridSearchCV(KernelRidge(kernel="rbf"), {"alpha": [1e-2, 1e-1, 1.0], "gamma": [0.01, 0.03, 0.1, 0.3]}, cv=3)
    m.fit(sc.transform(train_x), train_y)
    p = m.predict(sc.transform(test_x))
    return 1 - np.mean((test_y - p) ** 2) / test_y.var()


def test_toy(out):
    bank, parcels, latents = toy_bank(out)
    run = out / "toyrun"
    B.main(["train", str(bank), str(parcels), str(run), "--seed", "7", "--key", "TOY", "--steps", "600",
            "--boxes", "4", "--subjects", "32", "--units", "8", "--jitter", "1", "--every", "200", "--window", "14",
            "--device", DEVICE])
    recs = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert (run / "DONE").exists() and len(recs) == 3
    cfg = json.loads((run / "config.json").read_text())
    labels = torch.from_numpy(np.load(parcels)["TOY"].astype(np.int64)).to(DEVICE)
    centres = torch.from_numpy(B.box_centres(labels.cpu().numpy(), 4)).to(DEVICE)
    (vt1, vfl), vids = B.load_split(bank, "val", torch.device(DEVICE))
    model0 = B.BoxCode(4, 8, 14).to(DEVICE)
    model0.load_state_dict(torch.load(run / "model_0.pt", map_location=DEVICE))
    before = B.monitor(model0, (vt1, vfl), labels, centres, torch.arange(64, device=DEVICE), 14, 4)
    after = recs[-1]
    assert after["val_top1"] > max(4 / 64, before[1] + 0.05), (before, after)
    assert after["val_loss"] < before[0], (before, after)
    for kind in ("trained", "untrained"):
        B.main(["export", str(run), str(out / f"toy_{kind}.npz"), "--device", DEVICE]
               + (["--untrained"] if kind == "untrained" else []))
    r2 = {}
    for kind in ("trained", "untrained"):
        e = np.load(out / f"toy_{kind}.npz")
        meta = json.loads(str(e["meta"]))
        assert meta["untrained"] == (kind == "untrained") and meta["units"] == 8 and meta["boxes"] == 4
        for split in B.SPLITS:
            assert e[f"{split}_t1"].shape == (len(latents[split]), 4, 8) and np.isfinite(e[f"{split}_t1"]).all()
            assert e[f"{split}_flair"].shape == e[f"{split}_t1"].shape
            assert len(e[f"{split}_ids"]) == len(latents[split])
        r2[kind] = [kernel_r2(e["train_t1"][:, b], latents["train"][:, b], e["test_t1"][:, b], latents["test"][:, b])
                    for b in range(4)]
    assert min(r2["trained"]) > 0.5 and np.mean(r2["trained"]) > np.mean(r2["untrained"]), r2
    assert cfg["precision"] == ("float16 autocast" if DEVICE == "cuda" else "float32")
    print(f"toy: val top-1 {before[1]:.2f} -> {after['val_top1']:.2f} (chance {1 / 64:.3f}); each box's latent from "
          f"the T1 code on the test split R2 {', '.join(f'{v:.2f}' for v in r2['trained'])} (random weights "
          f"{', '.join(f'{v:.2f}' for v in r2['untrained'])}); exports complete ({DEVICE})")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    test_windows()
    test_infonce()
    test_chunks()
    test_toy(out)
    print("TEST BOX_INFONCE PASSES")
