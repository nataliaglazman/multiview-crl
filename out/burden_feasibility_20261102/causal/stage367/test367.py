"""Stage 367 on made-up people. python test367.py units | python test367.py world CHECKOUT_D | python test367.py driver (one367's main with made-up tables)"""
import json
import sys
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
COUNTS = {"train": 150, "val": 40, "test": 40}
NAMES = json.loads((HERE.parent / "stage330" / "score_r2.json").read_text())["names"]
N = sum(COUNTS.values())
IDS = np.array([f"made-up-{i:04d}" for i in range(N)])


def latents():
    r = np.random.default_rng(0)
    return r.standard_normal((N, 8)), r.standard_normal((N, 6)), r


def raw():
    """253 measures: 8 shared factors, noise; the six of interest also carry a factor of their own."""
    import one367 as M

    shared, own, r = latents()
    w = r.standard_normal((8, len(NAMES)))
    x = shared @ w + .5 * r.standard_normal((N, len(NAMES)))
    for j, c in enumerate(M.SIX.values()):
        x[:, NAMES.index(c)] += 3 * own[:, j]
    return {s: (1500.0 + 10 * r.standard_normal(), {c: float(np.exp(.02 * v + 3)) for c, v in zip(NAMES, row)}, dict.fromkeys(("SV", "CV", "TA", "SA"), True)) for s, row in zip(IDS, x)}


def driver():
    sys.argv = sys.argv[1:]
    import adni_anchors as A
    import one367
    import shared_measures as SM

    main = set(IDS[np.r_[0:120, 150:N]])  # 30 training people have no measures
    with mock.patch.object(A, "load_anchors", lambda *a, **k: ({s: 0 for s in main}, main, None)), mock.patch.object(SM, "raw_measures", lambda *a: (raw(), [(c, c[-2:]) for c in NAMES], {})):
        one367.main()


def world(root):
    """Saved files as the real ones: boxes, checkpoints, curves, exports, joined codes, stage 330's report."""
    import torch

    import one367 as M
    import window330 as W

    adni, shared_own = Path(root) / "adni", latents()
    shared, own, r = shared_own
    for f in ("stage330/boxes", "stage330/curves", "stage330/exports", "stage330/joined", "stage305/joined", "bank_n4_192", "runs"):
        (adni / f).mkdir(parents=True, exist_ok=True)
    cut = np.cumsum([0, *COUNTS.values()])
    part = {s: slice(a, b) for s, a, b in zip(M.SPLITS, cut[:-1], cut[1:])}
    ids = {f"ids_{s}": IDS[part[s]] for s in M.SPLITS}
    for s in M.SPLITS:
        np.save(adni / f"bank_n4_192/{s}_ids.npy", IDS[part[s]].astype(object))

    def save(path, x):
        np.savez(path, **{f"code_{s}": x[:, part[s]].astype(np.float32) for s in M.SPLITS}, **ids, meta="{}")

    joined = {s: r.standard_normal((2, N, 512)) for s in M.SEEDS}
    for region, mine in (("g09", (0, 2, 4)), ("g10", (1, 3, 5))):
        _, mask = W.region_mask(16, region)
        inside = mask[W.box_of(mask)]
        z = np.hstack([shared, 1.5 * own[:, mine]])
        grid = [(n + 5) // 6 for n in inside.shape]  # each factor lights up its own 6-voxel cells
        cells = r.integers(0, z.shape[1] * 3, grid)
        full = cells.repeat(6, 0).repeat(6, 1).repeat(6, 2)[tuple(slice(0, n) for n in inside.shape)]
        x = np.concatenate([z, np.zeros((N, z.shape[1] * 2))], 1)[:, full] + r.standard_normal((N, *inside.shape), dtype=np.float32)
        x = np.where(inside, x, 0).astype(np.float16)
        for s in M.SPLITS:
            np.save(W.cut_file(adni / "stage330/boxes", 16, region, s, "t1"), x[part[s]])
        place = tuple(slice((96 - n) // 2, (96 - n) // 2 + n) for n in inside.shape)
        for seed in M.SEEDS:
            (adni / f"stage330/curves/F16_{region}_s{seed}.json").write_text(json.dumps({"stop": 4000}))
            for step in (4000, 0):
                torch.manual_seed(seed + step)
                net = M.network()
                run = adni / "runs" / M.RUN.format(r=region, s=seed)
                run.mkdir(exist_ok=True)
                if step:
                    torch.save({"model": {**{f"encoder.net.{k}": v for k, v in net.state_dict().items()}, "encoder_v1.net.0.bias": torch.zeros(16)}}, run / "model_04000.pt")
                with torch.no_grad():
                    code = []
                    for i in range(0, N, 23):
                        v = torch.zeros(len(x[i : i + 23]), 1, 96, 96, 96)
                        v[(slice(None), 0, *place)] = torch.from_numpy(x[i : i + 23].astype(np.float32))
                        code.append(net(v).numpy())
                code = np.stack([np.concatenate(code), r.standard_normal((N, 32))])
                save(adni / "stage330/exports" / f"{run.name}_step{step:05d}.npz", code)
                if step:
                    i = 32 * int(region[1:])
                    joined[seed][:, :, i : i + 32] = code
    for s in M.SEEDS:
        save(adni / f"stage330/joined/F16_s{s}.npz", joined[s])
        save(adni / f"stage305/joined/R512_s{s}.npz", joined[s] + .5 * r.standard_normal((2, N, 512)))
    save(adni / "stage330/joined/F64_s42.npz", r.standard_normal((2, N, 2048)))
    (adni / "stage330/score_r2.json").write_text(json.dumps({"names": NAMES, "tables": {"own": {"per_measure": {k: [0.0] * 253 for k in ("F16", "F64")}}}}))


def units():
    import one367 as M
    from sklearn.linear_model import Ridge

    r = np.random.default_rng(3)
    x = r.standard_normal((90, 300)) * r.uniform(.1, 5, 300) + 4
    x[:, 7] = 2.0
    y = x[:, :8] @ r.standard_normal((8, 8)) + r.standard_normal((90, 8))
    fit, out = np.arange(60), np.arange(60, 90)
    kf, ko, p = M.gram([x[:, :100].astype(np.float32), x[:, 100:].astype(np.float32)], fit, out)
    assert p == 299
    pred, best = M.ridge(kf, ko, y[fit])
    z = np.delete(x, 7, 1).astype(np.float32).astype(np.float64)
    z = (z - z[fit].mean(0)) / z[fit].std(0)
    for j in range(8):
        a = M.ALPHAS[best[j]] * p
        assert np.allclose(Ridge(alpha=a).fit(z[fit], y[fit, j]).predict(z[out]), pred[:, j], atol=1e-5)
        err = [sum((Ridge(alpha=b * p).fit(z[np.delete(fit, i)], y[np.delete(fit, i), j]).predict(z[[i]])[0] - y[i, j]) ** 2 for i in fit) for b in M.ALPHAS] if j < 2 else None
        assert err is None or np.argmin(err) == best[j]
    _, _, vt = np.linalg.svd(z[fit], full_matrices=False)  # five components, natural proportions
    pred, best = M.ridge(kf, ko, y[fit], 5)
    t = z @ vt[:5].T
    assert np.allclose(Ridge(alpha=M.ALPHAS[best[0]] * p).fit(t[fit], y[fit, 0]).predict(t[out]), pred[:, 0], atol=1e-5)
    y, q = y[out], y[out] + r.standard_normal((30, 8))
    w = np.stack([np.bincount(r.integers(0, 30, 30), minlength=30) for _ in range(5)]).astype(float)
    i = np.repeat(np.arange(30), w[2].astype(int))
    assert np.allclose(M.marks(y, q, w)[2], M.r2(y[i], q[i])) and np.allclose(M.marks(y, q)[0], M.r2(y, q))
    print("UNITS PASS")


{"units": units, "driver": driver, "world": lambda: world(sys.argv[2])}[sys.argv[1]]() if __name__ == "__main__" else None
