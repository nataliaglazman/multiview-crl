"""Stage 394 (rules: NOTES.md): the leftovers of stage 302's bank after a first code (a Wr run), and the looks before training. After stage 392's peel392.py, with the whole brain in place of a region.

    python causal/stage394/build394.py bank SEED...        the leftover bank of each Wr seed, checked        (repo root; PYTHONPATH as run394.sh)
    python causal/stage394/build394.py look SEED...        stop 1 (memorised?), stop 2 (is the spot still there?), and the straight-line list (look.json, looks.txt)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
D = S.parents[1]
sys.path[:0] = [str(S.parent / "stage302"), str(S.parent / "stage277")]
STORE = Path("/data/natalia/stage394")
BANK = D / "bank_causal_nofield_fixedpos_s302a"
SPLITS, VIEWS = {"train": 2000, "val": 400, "test": 1000}, ("t1_04", "flair")
RIDGE, SECOND_WAY, NOTHING = 1e-3, 1e-2, 1e-3
COMPONENTS, PAIRS = 100, 11
WR = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_nb1999_codebatch_predict0_c11_20k_s{}"


def bank_of(seed):
    return D / f"bank_causal_nofield_fixedpos_s302a_left394_a{seed}"


def first_code(seed):
    """(2, people, 11) a split, from the saved network at step 20,000 on the unmoved scans; the test codes must be the stored bundle's."""
    import bundle277
    import warm

    bundle277.check_trainer()
    device = warm.pick_device()
    _, model, pool, residual, step = bundle277.load(D / "runs" / WR.format(seed), device)
    if step != 20000 or residual:
        raise SystemExit(f"Wr s{seed}: step {step}, residual {residual}")
    code = {s: np.stack(warm.features(model, warm.Bank(str(BANK), s, VIEWS[0], n), device, pool=pool)["code"]).astype(np.float64) for s, n in SPLITS.items()}
    with np.load(S.parent / "stage302/bundles" / (WR.format(seed) + ".npz"), allow_pickle=True) as b:
        kept = np.stack([b["emb_view1"], b["emb_view2"]])
    far = float((np.abs(code["test"] - kept).max((1, 2)) / kept.std(1).mean(1)).max())
    if far > 1e-3:
        raise SystemExit(f"Wr s{seed}: its codes are not the bundle's ({far:.1e} SD)")
    return code


def learned(scans, code):
    """The mean scan and 11 directions of length 1 at right angles, with the span of the images of the code's numbers (straight-line fit, ridge)."""
    x, mean = code - code.mean(0), scans.mean(0)
    s = x.T @ x / len(x)
    images = np.linalg.solve(s + RIDGE * np.trace(s) / len(s) * np.eye(len(s)), x.T @ (scans - mean) / len(x))
    q, r = np.linalg.qr(images.T)
    if not np.abs(np.diag(r)).min() > 1e-9 * np.abs(np.diag(r)).max():
        raise SystemExit("the images span fewer directions")
    return mean, images, q.T


def flat(split, view, at=None):
    x = np.load(BANK / f"{split}_{view}.npy", mmap_mode="r")
    x = np.asarray(x).reshape(len(x), -1)
    return (x if at is None else x[:, at]).astype(np.float64)


def build(seed):
    t0, out, real = time.time(), bank_of(seed), STORE / f"bank_a{seed}"
    if (real / "DONE").exists():
        return print(f"bank a{seed} is there", flush=True)
    real.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        out.symlink_to(real)
    code, report = first_code(seed), {"first code": WR.format(seed)}
    np.save(real / "code_train.npy", code["train"]), np.save(real / "code_test.npy", code["test"])
    for v, view in enumerate(VIEWS):
        at = np.flatnonzero((np.load(BANK / f"train_{view}.npy", mmap_mode="r") != 0).any(0).ravel())
        x = flat("train", view, at)
        mean, images, q = learned(x, code["train"][v])
        x -= mean
        left = x - (x @ q.T) @ q
        size = float(np.sqrt(((x + mean) ** 2).sum() / (left**2).sum()))
        c = code["train"][v] - code["train"][v].mean(0)
        slope = float(np.abs(c.T @ left / len(left) / c.std(0)[:, None]).max() / np.sqrt((left**2).mean()))
        report[view] = {"voxels": len(at), "share left": float((left**2).sum() / (x**2).sum()), "size": size, "largest slope on the first code": slope, "second way": 0.0, "test voxels outside": 0}
        if slope > NOTHING:
            raise SystemExit(f"a{seed} {view}: the first code still predicts the training leftovers")
        np.savez(real / f"fit_{view}.npz", at=at, mean=mean, patterns=q, size=size)
        for s, n in SPLITS.items():
            y = x + mean if s == "train" else flat(s, view, at)
            whole = np.load(BANK / f"{s}_{view}.npy", mmap_mode="r")
            if s == "test":
                report[view]["test voxels outside"] = int((np.asarray(whole) != 0).sum() - (y != 0).sum())
            z = y - mean
            z = (z - (z @ q.T) @ q) * size
            full = np.zeros((n, 64**3), dtype=np.float16)
            full[:, at] = z
            if len(whole) != n or not np.isfinite(full).all():
                raise SystemExit(f"a{seed} {s} {view}: {len(whole)} people, or not finite")
            for i in np.linspace(0, n - 1, 8).astype(int):  # a second way: the scan afresh, least squares on the images as they came
                a = np.asarray(whole[i], dtype=np.float64).ravel()[at] - mean
                want = (a - np.linalg.lstsq(images.T, a, rcond=None)[0] @ images) * size
                report[view]["second way"] = max(report[view]["second way"], float(np.abs(full[i, at] - want).max() / want.std()))
            np.save(real / f"{s}_{view}.npy", full.reshape(n, 64, 64, 64))
            del full, z, y
        if report[view]["second way"] > SECOND_WAY:
            raise SystemExit(f"a{seed} {view}: the second way differs by {report[view]['second way']:.1e}")
        del x, left
    for f in ("bank302.json", "causal_adj.npy", *(f"{s}_{k}.npy" for s in SPLITS for k in ("vox", "zc", "cells"))):
        (real / f).write_bytes((BANK / f).read_bytes())
    import warm

    rows = np.array([700, 3, 1999])
    window = warm.Bank(str(out), "train", VIEWS[0], None).images(rows, "cpu").numpy()
    if not all(np.array_equal(window[v * 3 + k, 0], np.load(real / f"train_{view}.npy", mmap_mode="r")[r].astype(np.float32)) for v, view in enumerate(VIEWS) for k, r in enumerate(rows)):
        raise SystemExit("the trainer does not see the leftovers")
    (real / "left394.json").write_text(json.dumps(report, indent=1) + "\n")
    (real / "DONE").write_text("built\n")
    print(f"BANK a{seed}: {time.time() - t0:.0f} s", json.dumps({v: {k: round(x, 5) for k, x in report[v].items()} for v in VIEWS}), flush=True)


def strength(x, own, rng):
    """Size of the image of the spot's own part (slope of each voxel on it), its chance level from shuffled people taken off."""
    own = (own - own.mean()) / own.std()
    x = x - x.mean(0)
    size = lambda o: float(((o @ x / len(x)) ** 2).sum())
    return np.sqrt(max(size(own) - np.mean([size(rng.permutation(own)) for _ in range(20)]), 0.0))


def components(train, test):
    """COMPONENTS strongest components, learned on the training people, spread 1 there."""
    m = train.mean(0)
    train, test = train - m, test - m
    lam, u = np.linalg.eigh(train @ train.T)
    u, lam = u[:, ::-1][:, :COMPONENTS], lam[::-1][:COMPONENTS]
    return u * np.sqrt(len(u)), (test @ train.T) @ u / lam * np.sqrt(len(u))


def look(seed):
    import spot302 as S2

    sys.path.insert(0, str(S.parent / "stage188"))
    import memorisation as M

    rng, real = np.random.default_rng([394, seed]), STORE / f"bank_a{seed}"
    train, test = np.load(real / "code_train.npy"), np.load(real / "code_test.npy")
    both = [M.standardized(train[v], test[v]) for v in range(2)]
    a, b = M.cross_view(np.stack([p[0] for p in both]), np.stack([p[1] for p in both]))
    out = {"agreement of the two views, training people": a, "new people": b, "drop": a - b, "spot left": {}}
    own, cube, parts = np.load(BANK / "test_zc.npy")[:, S2.DIM].astype(np.float64), np.flatnonzero(S2.box_mask(S2.CUBE).ravel()), []
    for view in VIEWS:
        left, size = np.load(real / f"test_{view}.npy").reshape(1000, -1), float(np.load(real / f"fit_{view}.npz")["size"])
        before, after = strength(flat("test", view, cube), own, rng), strength(left[:, cube].astype(np.float64) / size, own, rng)
        out["spot left"][view] = {"scans": before, "leftovers": after, "share": after / before}
        at = np.load(real / f"fit_{view}.npz")["at"]
        parts.append(components(np.load(real / f"train_{view}.npy").reshape(2000, -1)[:, at].astype(np.float32), left[:, at].astype(np.float32)))
    (x, p), (y, q) = parts
    u, r, w = np.linalg.svd(x.T @ y / len(x))
    codes = p @ u[:, :PAIRS], q @ w.T[:, :PAIRS]
    out["the list's agreement in new people"] = [float(np.corrcoef(codes[0][:, k], codes[1][:, k])[0, 1]) for k in range(PAIRS)]
    np.savez(real / "list11.npz", t1=codes[0], flair=codes[1])
    (real / "look.json").write_text(json.dumps(out, indent=1) + "\n")
    s = out["spot left"]
    print(f"LOOK a{seed}: agreement of the views {a:.3f} in training people, {b:.3f} in new, drop {a - b:+.3f}; the spot's image left T1 {s[VIEWS[0]]['share']:.2f}, FLAIR {s[VIEWS[1]]['share']:.2f}; "
          f"the list's pairs agree at {out['the list' + chr(39) + 's agreement in new people'][0]:.2f} to {out['the list' + chr(39) + 's agreement in new people'][-1]:.2f}", flush=True)
    return out


if __name__ == "__main__":
    os.chdir(D.parents[1])
    for k in map(int, sys.argv[2:]):
        {"bank": build, "look": look}[sys.argv[1]](k)
