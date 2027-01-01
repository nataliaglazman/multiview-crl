"""Stage 399 (rules: rules_frozen.md): one more round of peeling for the five chains of stage 394. Repository root, env399.sh.

    python causal/stage399/peel399.py bank ROUND        each chain's leftovers after ALL its codes so far: the ORIGINAL scans, the span of the pattern images of all its numbers taken out
    python causal/stage399/peel399.py codes ROUND       the round's new codes (stage 302's bundles, trained and untrained; numbers of the training people)
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
sys.path[:0] = [str(S.parent / "stage394"), str(S.parent / "stage302"), str(S.parent / "stage277"), str(S.parent / "stage278")]
sys.path.insert(0, str(S.parent / "stage267"))  # before anything of stage 302, whose modules bring another warm.py onto the path
import warm  # noqa: E402

import build394 as B  # noqa: E402

D, STEPS = S.parents[1], int(os.environ.get("STEPS399", 20000))
STORE = Path("/data/natalia/stage399" if STEPS == 20000 else "/data/natalia/stage399/smoke")
OUT = S if STEPS == 20000 else S / "smoke"
CHAINS = tuple(map(int, os.environ.get("CHAINS399", "6 7 8 9 10").split()))
if Path(warm.__file__).parent.name != "stage267":
    raise SystemExit("not stage 267's warm.py")
SEED = {3: 10, 4: 15, 5: 20}  # the new network's seed in chain a at each round: a + this (16 to 20, 21 to 25, 26 to 30)
TAG = "" if STEPS == 20000 else "smoke_"


def bank(a, r):
    return D / f"bank_causal_nofield_fixedpos_s302a_left399_{TAG}a{a}_r{r}"


def run(a, r):
    """The name of chain a's network of round r (1: Wr's own, 2: stage 394's, from 3 on this stage's)."""
    if r == 1:
        return B.WR.format(a)
    if r == 2:
        return f"ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_left394_a{a}_nb1999_codebatch_predict0_c11_20k_s{a + 5}"
    return f"ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_left399_{TAG}a{a}_r{r}_nb1999_codebatch_predict0_c11_20k_s{a + SEED[r]}"


def bundle(a, r, floor=False):
    folder = {1: S.parent / "stage302/bundles", 2: S.parent / "stage394/bundles"}.get(r, OUT / "bundles")
    return folder / f"{run(a, r)}{'.floor' if floor else ''}.npz"


def test_code(a, r):
    with np.load(bundle(a, r), allow_pickle=True) as b:
        return np.stack([b["emb_view1"], b["emb_view2"]])


def train_code(a, r):
    """The 2,000 training people's numbers, from the input this network was trained on; the test numbers must be the bundle's."""
    path = STORE / "codes" / f"a{a}_r{r}.npy" if r > 1 else B.STORE / f"bank_a{a}" / "code_train.npy"
    if not path.exists():
        import bundle277

        device = warm.pick_device()
        report, model, pool, residual, step = bundle277.load(D / "runs" / run(a, r), device)
        root = report["args"]["bank"]
        want = B.bank_of(a) if r == 2 else bank(a, r)
        if step != (20000 if r == 2 else STEPS) or residual or Path(root).name != want.name:
            raise SystemExit(f"{run(a, r)}: step {step}, bank {root}")
        code = {s: np.stack(warm.features(model, warm.Bank(root, s, B.VIEWS[0], B.SPLITS[s]), device, pool=pool)["code"]).astype(np.float64) for s in ("train", "test")}
        kept = test_code(a, r)
        if np.abs(code["test"] - kept).max() > 1e-3 * kept.std():
            raise SystemExit(f"{run(a, r)}: its codes are not the bundle's")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, code["train"])
    return np.load(path)


def learned(x, codes):
    """x: the training people's scans less their mean. The pattern images of all numbers together, each at unit spread (straight-line fit, ridge), and directions at right angles with their span."""
    c = codes - codes.mean(0)
    c = c / c.std(0)
    s = c.T @ c / len(c)
    images = np.linalg.solve(s + B.RIDGE * np.trace(s) / len(s) * np.eye(len(s)), c.T @ x / len(x))
    q, r = np.linalg.qr(images.T)
    if not np.abs(np.diag(r)).min() > 1e-9 * np.abs(np.diag(r)).max():
        raise SystemExit("the images span fewer directions")
    return images, q.T, c


def build(a, r):
    t0, out, real = time.time(), bank(a, r), STORE / f"bank_a{a}_r{r}"
    if (real / "DONE").exists():
        return print(f"bank a{a} r{r} is there", flush=True)
    real.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        out.symlink_to(real)
    codes, report = np.concatenate([train_code(a, k) for k in range(1, r)], axis=2), {"codes taken out": [run(a, k) for k in range(1, r)]}
    cube = B_cube()
    for v, view in enumerate(B.VIEWS):
        at = np.flatnonzero((np.load(B.BANK / f"train_{view}.npy", mmap_mode="r") != 0).any(0).ravel())
        x = B.flat("train", view, at)
        mean = x.mean(0)
        x -= mean
        images, q, c = learned(x, codes[v])
        left = x - (x @ q.T) @ q
        size = float(np.sqrt(((x + mean) ** 2).sum() / (left**2).sum()))
        slope = float(np.abs(c.T @ left / len(left)).max() / np.sqrt((left**2).mean()))
        report[view] = {"patterns": len(q), "share left": float((left**2).sum() / (x**2).sum()), "size": size, "largest slope on an earlier number": slope, "second way": 0.0}
        if slope > B.NOTHING:
            raise SystemExit(f"a{a} r{r} {view}: an earlier code still predicts the training leftovers ({slope:.1e})")
        for s, n in B.SPLITS.items():
            z = (x if s == "train" else B.flat(s, view, at) - mean)
            if s == "test":
                report[view]["spot"] = spot(z, view, at, q, cube)
            z = (z - (z @ q.T) @ q) * size
            full = np.zeros((n, 64**3), dtype=np.float16)
            full[:, at] = z
            if not np.isfinite(full).all():
                raise SystemExit(f"a{a} r{r} {s} {view}: not finite")
            whole = np.load(B.BANK / f"{s}_{view}.npy", mmap_mode="r")
            for i in np.linspace(0, n - 1, 8).astype(int):  # a second way: the scan afresh, least squares on the images as they came
                y = np.asarray(whole[i], dtype=np.float64).ravel()[at] - mean
                want = (y - np.linalg.lstsq(images.T, y, rcond=None)[0] @ images) * size
                report[view]["second way"] = max(report[view]["second way"], float(np.abs(full[i, at] - want).max() / want.std()))
            np.save(real / f"{s}_{view}.npy", full.reshape(n, 64, 64, 64))
            del full, z
        if report[view]["second way"] > B.SECOND_WAY:
            raise SystemExit(f"a{a} r{r} {view}: the second way differs by {report[view]['second way']:.1e}")
        del x, left
    for f in ("bank302.json", "causal_adj.npy", *(f"{s}_{k}.npy" for s in B.SPLITS for k in ("vox", "zc", "cells"))):
        (real / f).write_bytes((B.BANK / f).read_bytes())
    rows = np.array([700, 3, 1999])
    window = warm.Bank(str(out), "train", B.VIEWS[0], None).images(rows, "cpu").numpy()
    if not all(np.array_equal(window[v * 3 + k, 0], np.load(real / f"train_{view}.npy", mmap_mode="r")[i].astype(np.float32)) for v, view in enumerate(B.VIEWS) for k, i in enumerate(rows)):
        raise SystemExit("the trainer does not see the leftovers")
    (real / "left399.json").write_text(json.dumps(report, indent=1) + "\n")
    (real / "DONE").write_text("built\n")
    print(f"BANK a{a} r{r}: {time.time() - t0:.0f} s; " + "; ".join(f"{w} {report[w]['patterns']} patterns, share left {report[w]['share left']:.3f}, spot left {report[w]['spot']['left']:.3f}, beside the rest of its cube {report[w]['spot']['scans']:.3f} -> {report[w]['spot']['leftovers']:.3f}, second way {report[w]['second way']:.1e}" for w in B.VIEWS), flush=True)


def B_cube():
    import spot302 as S2

    return S2.box_mask(S2.CUBE).ravel()


def spot(y, view, at, q, cube):
    """Described: how much of the spot (the scan less the same person's scan without it) the projection leaves in new people, and its size beside everything else that differs in its cube (stage 394's spot_left394.py)."""
    norm = lambda x: float(np.sqrt((x**2).sum()))
    d = y - np.load(D / f"bank_causal_nofield_fixedpos/test_{view}.npy", mmap_mode="r").reshape(1000, -1)[:, at]
    d, y, inside = d - d.mean(0), y - y.mean(0), cube[at]
    b, a = d - (d @ q.T) @ q, y - (y @ q.T) @ q
    return {"left": norm(b) / norm(d), "scans": norm(d[:, inside]) / norm((y - d)[:, inside]), "leftovers": norm(b[:, inside]) / norm((a - b)[:, inside])}


def codes(a, r):
    (OUT / "bundles").mkdir(parents=True, exist_ok=True)
    for floor in (False, True):
        if not bundle(a, r, floor).exists():
            subprocess.run([sys.executable, str(S.parent / "stage302/bundle302.py"), str((D / "runs" / run(a, r)).relative_to(D.parents[1])), str(bundle(a, r, floor)), *(["--untrained"] if floor else [])], check=True)
    train_code(a, r)


if __name__ == "__main__":
    os.chdir(D.parents[1])
    for a in CHAINS:
        {"bank": build, "codes": codes}[sys.argv[1]](a, int(sys.argv[2]))
