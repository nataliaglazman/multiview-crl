"""Stage 398 (rules: RULES.md): turn up the quiet parts of the simulated scans, before contrastive training. Processor only.

    python quiet398.py zero             check (i): with the exponent 0 and the mean scan put back, every scan is the old one, byte for byte, also as the trainer sees it (nothing is written)
    python quiet398.py build            the changed bank -> /data/natalia/stage398/bank, with its link beside the other banks
    python quiet398.py sizes            check (ii): what one SD of the spot and of the other factors changes in a scan, before and after -> sizes.json

The step, one set a scan type, learned on the 2,000 training people: m = mean scan; patterns v_i with variances l_i, from the people-by-people matrix;
changed scan = scale * W (x - m), W = w0 I + sum_i (w_i - w0) v_i v_i', w_i = (l_i + FLOOR l_1)^-EXPONENT, w0 = (0 + FLOOR l_1)^-EXPONENT (everything outside the patterns).
scale brings the training scans' spread (root of the summed variance over voxels) back to that of the unchanged scans. Voxels that are 0 in every training scan stay 0.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
D = H.parents[1]
STORE = Path("/data/natalia/stage398")
OLD, MAIN, NEW = D / "bank_causal_nofield_fixedpos_s302a", D / "bank_causal_nofield_fixedpos", D / "bank_causal_nofield_fixedpos_s302a_quiet398"
SPLITS, VIEWS = {"train": 2000, "val": 400, "test": 1000}, ("t1_04", "flair")
FLOOR, EXPONENT = .01, .5


def flat(root, split, view, at=None):
    x = np.load(root / f"{split}_{view}.npy", mmap_mode="r")
    x = np.asarray(x).reshape(len(x), -1)
    return (x if at is None else x[:, at]).astype(np.float32)


def learn(x, floor=FLOOR, exponent=EXPONENT):
    """x: people x voxels, training people only."""
    m = x.mean(0, dtype=np.float64)
    y = (x - m).astype(np.float32)
    lam, u = np.linalg.eigh((y @ y.T).astype(np.float64))
    keep = lam > 1e-7 * lam[-1]
    lam, u = lam[keep][::-1], u[:, keep][:, ::-1]
    v = (y.T @ (u / np.sqrt(lam)).astype(np.float32)).T          # patterns x voxels, length 1
    var = lam / len(y)
    w, w0 = (var + floor * var[0]) ** -exponent, float((floor * var[0]) ** -exponent)
    return dict(mean=m, patterns=v, var=var, weights=w, outside=w0, scale=float(np.sqrt(var.sum() / (var * w**2).sum())))


def linear(f, y):
    """scale * W y, for rows y of scans with the mean taken out, or of images of a factor."""
    p = y.astype(np.float32) @ f["patterns"].T
    return (f["scale"] * f["outside"]) * y + (p * (f["scale"] * (f["weights"] - f["outside"])).astype(np.float32)) @ f["patterns"]


def voxels(view):
    return np.flatnonzero((np.load(OLD / f"train_{view}.npy", mmap_mode="r") != 0).any(0).ravel())


def zero():
    import warm

    worst, beyond, rows = 0, 0, np.array([700, 3, 1999, 41])
    seen = {}
    for view in VIEWS:
        at = voxels(view)
        f = learn(flat(OLD, "train", view, at), exponent=0.)
        print(f"{view}: {len(at)} voxels, {len(f['var'])} patterns, scale {f['scale']!r}, weights all 1: {bool((f['weights'] == 1).all() and f['outside'] == 1)}")
        for split, n in SPLITS.items():
            raw = np.load(OLD / f"{split}_{view}.npy", mmap_mode="r")
            for i in range(0, n, 200):
                x = np.asarray(raw[i:i + 200]).reshape(-1, 64**3)
                full = np.zeros_like(x)
                full[:, at] = linear(f, x[:, at].astype(np.float64) - f["mean"]) + f["mean"]
                far = full != x
                far[:, at] = full[:, at] != x[:, at]
                inside = np.zeros(64**3, dtype=bool)
                inside[at] = True
                worst += int(far[:, inside].sum())
                beyond += int(far[:, ~inside].sum())   # brain in this scan, but in no training scan: the rules set these voxels to 0
                if split == "train":
                    for k in np.flatnonzero((rows >= i) & (rows < i + 200)):
                        seen[view, k] = full[rows[k] - i].reshape(64, 64, 64)
            print(f"  {split}: {n} scans, voxels that differ so far {worst}", flush=True)
    window = warm.Bank(str(OLD), "train", VIEWS[0], None).images(rows, "cpu").numpy()
    same = all(np.array_equal(window[v * len(rows) + k, 0], seen[view, k].astype(np.float32)) for v, view in enumerate(VIEWS) for k in range(len(rows)))
    print("CHECK (i)", "PASSES" if worst == 0 and same else "FAILS", f"voxels that differ: {worst}; voxels that are brain in no training scan and so become 0: {beyond}, all splits and both scan types; the trainer's own loader gives the same input: {same}. Without putting the mean back the result is x - m, not x.")


def build():
    import warm

    t0, real = time.time(), STORE / "bank"
    if (real / "DONE").exists():
        return print("built before")
    real.mkdir(parents=True, exist_ok=True)
    report = {"floor": FLOOR, "exponent": EXPONENT}
    for view in VIEWS:
        at = voxels(view)
        x = flat(OLD, "train", view, at)
        f = learn(x)
        np.savez(STORE / f"fit_{view}.npz", at=at, **f)
        r = report[view] = {"voxels": len(at), "patterns": len(f["var"]), "scale": f["scale"], "weight of the quietest over the loudest pattern": float(f["weights"][-1] / f["weights"][0]),
                            "patterns louder than the floor": int((f["var"] > FLOOR * f["var"][0]).sum()), "test voxels outside": 0}
        for split, n in SPLITS.items():
            raw = np.load(OLD / f"{split}_{view}.npy", mmap_mode="r")
            out, size = np.zeros((n, 64**3), dtype=np.float16), []
            for i in range(0, n, 200):
                y = np.asarray(raw[i:i + 200]).reshape(-1, 64**3)
                r["test voxels outside"] += int((y != 0).sum() - (y[:, at] != 0).sum())
                y = (y[:, at].astype(np.float64) - f["mean"]).astype(np.float32)
                z = linear(f, y)
                off = y - (y @ f["patterns"].T) @ f["patterns"]
                size.append([(y**2).sum(), (off**2).sum(), (z**2).sum(), ((f["scale"] * f["outside"] * off) ** 2).sum()])
                out[i:i + 200, at] = z
            if not np.isfinite(out).all():
                raise SystemExit("not finite")
            a = np.sum(size, 0, dtype=np.float64)
            r[split] = {"spread before": float(np.sqrt(a[0] / n)), "after": float(np.sqrt(a[2] / n)), "variance outside the patterns, before": float(a[1] / a[0]), "after ": float(a[3] / a[2])}
            np.save(real / f"{split}_{view}.npy", out.reshape(n, 64, 64, 64))
            # a second way for three people: solve on one scan with a full projection in double precision
            for i in (0, n // 2, n - 1):
                y = np.asarray(raw[i]).ravel()[at].astype(np.float64) - f["mean"]
                p = f["patterns"].astype(np.float64) @ y
                want = f["scale"] * (f["outside"] * (y - p @ f["patterns"]) + (f["weights"] * p) @ f["patterns"])
                if np.abs(out[i, at] - want).max() > 1e-2 * want.std():
                    raise SystemExit(f"{split} {view} {i}: the second way differs")
            del out
        print(view, json.dumps(r), flush=True)
        del x
    for k in ("bank302.json", "causal_adj.npy", *(f"{s}_{k}.npy" for s in SPLITS for k in ("vox", "zc", "cells"))):
        (real / k).write_bytes((OLD / k).read_bytes())
    if not NEW.exists():
        NEW.symlink_to(real)
    rows = np.array([700, 3, 1999])
    window = warm.Bank(str(NEW), "train", VIEWS[0], None).images(rows, "cpu").numpy()
    if not all(np.array_equal(window[v * 3 + k, 0], np.load(real / f"train_{view}.npy", mmap_mode="r")[q].astype(np.float32)) for v, view in enumerate(VIEWS) for k, q in enumerate(rows)):
        raise SystemExit("the trainer does not see the changed scans")
    (H / "build.json").write_text(json.dumps(report, indent=1) + "\n")
    (real / "DONE").write_text("built\n")
    print(f"BUILT in {time.time() - t0:.0f} s")


def images_of(x, own):
    """Slope of every voxel on each own part (all at once), and the size of each image with the part that chance adds taken off."""
    o = (own - own.mean(0)) / own.std(0)
    x = x - x.mean(0)
    inv = np.linalg.inv(o.T @ o)
    b = (inv @ o.T).astype(np.float32) @ x
    rest = float(((x - o.astype(np.float32) @ b) ** 2).sum(dtype=np.float64)) / (len(x) - o.shape[1] - 1)
    return b, np.sqrt(np.maximum((b.astype(np.float64) ** 2).sum(1) - np.diag(inv) * rest, 0))


def sizes():
    sys.path.insert(0, str(H.parent / "stage302"))
    import spot302 as S2
    sys.path.insert(0, str(H.parent / "stage267"))
    S2.B.CAUSAL_FACTORS = dict(S2.FACTORS8)
    import causal_bundle as C
    names, out = list(dict(S2.FACTORS8).values()), {}
    for view in VIEWS:
        with np.load(STORE / f"fit_{view}.npz") as z:
            f = {k: z[k] for k in z.files}
        at, res = f["at"], {}
        for split in ("train", "test"):
            zc = np.load(OLD / f"{split}_zc.npy").astype(np.float64)
            own = np.asarray(C.own_noise(zc, str(OLD), list(S2.FACTORS8)), dtype=np.float64)       # as stage 302's bundles
            x = flat(OLD, split, view, at) - f["mean"].astype(np.float32)
            d = flat(OLD, split, view, at) - flat(MAIN, split, view, at)          # the spot itself: the same person's scan with and without it
            s = names.index("spot")
            r = res[split] = {}
            for when, scan, spot in (("before", x, d), ("after", linear(f, x), linear(f, d))):
                _, size = images_of(scan, own)
                _, exact = images_of(spot, own)
                total = float(np.sqrt(((scan - scan.mean(0)) ** 2).sum(dtype=np.float64) / len(scan)))
                r[when] = {"total spread of a scan": total, "one SD of each own part": dict(zip(names, map(float, size))), "the spot, exact": float(exact[s])}
                loud = max((k for k in names if k != "spot"), key=lambda k: r[when]["one SD of each own part"][k])
                r[when] |= {"loudest": loud, "spot over loudest": float(exact[s] / size[names.index(loud)]), "spot over total": float(exact[s] / total)}
                print(view, split, when, json.dumps(r[when]), flush=True)
        out[view] = res
    (H / "sizes.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    {"zero": zero, "build": build, "sizes": sizes}[sys.argv[1]]()
