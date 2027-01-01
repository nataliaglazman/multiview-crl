"""Stage 392 (rules: causal/stage392/NOTES.md), "peel and repeat": what the first contrastive code (stage 330's F16, seed 42) leaves out of both scans, region by region, and the training on it.

  python peel392.py leftovers ADNI OUT [--jobs J]                      the check (check.json, the word TRAIN or STOP), and after TRAIN the leftovers of the 16 regions
  python peel392.py train ARM gPP CUTS BANK_2MM BANK RUN cold ...      window330.py's training (trainer/warm.py first on PYTHONPATH) on the leftovers
  python peel392.py export ARM gPP CUTS OUT_DIR RUN_FOLDER...          window330.py's own export

What differs from stage 330's training: CUTS holds leftovers in place of scans; gate M compares each window with the leftover worked out afresh from the whole scan; the trainer's copy takes --imix.
Files with one row a person (OUT/boxes) stay on the cluster. OUT/fits holds what the training people have in common (mean scan, patterns, size); the json files hold group numbers only.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "stage330"))
import window330 as W  # noqa: E402

WINDOW_SHA = "4ae52d88c660"
SPLITS, VIEWS, REGIONS, UNITS = ("train", "val", "test"), ("t1", "flair"), tuple(f"g{i:02d}" for i in range(16)), 32
RIDGE = 1e-3  # times the mean variance of the code's numbers
READERS, KINDS = ("line", "curve"), ("scans", "leftovers")
COMPONENTS, PAIRED, AGREE, ENOUGH, SHUFFLES = 100, 32, 0.3, 12, 20
FIRST = "adni_n4_192_F16_{g}_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s42"
COUNTS, WIDTHS, HOLD, ORDERS = (5, 10, 20, 40, 100), (0.25, 0.5, 1, 2, 4), np.logspace(-4, 4, 17), 3  # reading the first code (described): how many components, the kernel's width (times the median squared distance), the strength (times the mean eigenvalue); shuffles
SECOND_WAY, NOTHING = 1e-2, 1e-3  # a leftover worked out twice, and what the first code still says about a voxel in the training people, of the leftovers' spread (files hold half precision)
TRAINER_SHA = "980164f79e62"  # trainer/warm.py: stage 301's, which lets --imix go with --backbone ae


# --- what is taken out ---------------------------------------------------------------------------------------------


def columns(scans, step=16384):
    """The region's voxels in pieces, (people, columns) in float64, with where they lie."""
    for a in range(0, scans.shape[1], step):
        yield slice(a, a + step), scans[:, a : a + step].astype(np.float64)


def learned(scans, code, n_train):
    """What is learned on the training people: the mean scan and the 32 images of the code's numbers (a straight-line fit). `patterns`: 32 directions of length 1 at right angles, with the same span."""
    x, v = code - code.mean(0), scans.shape[1]
    s, cross, mean = x.T @ x / n_train, np.empty((code.shape[1], v)), np.empty(v)
    for at, z in columns(scans[:n_train]):
        mean[at] = z.mean(0)
        cross[:, at] = x.T @ (z - mean[at]) / n_train
    images = np.linalg.solve(s + RIDGE * np.trace(s) / len(s) * np.eye(len(s)), cross)
    return {"mean": mean, "images": images, "patterns": right_angles(images)}


def right_angles(rows):
    q, r = np.linalg.qr(rows.T)
    if not np.abs(np.diag(r)).min() > 1e-9 * np.abs(np.diag(r)).max():
        raise SystemExit(f"{len(rows)} patterns span fewer directions")
    return q.T


def peel(centred, patterns):
    """The part of a scan along the patterns is taken out: one fixed step, the same for everyone. No person's own code enters."""
    return centred - (centred @ patterns.T) @ patterns


def leftover(scans, fit):
    """(people, voxels of the region) -> leftovers, in float64."""
    return peel(np.asarray(scans, dtype=np.float64) - fit["mean"], fit["patterns"]) * fit["size"]


# --- the check before training ---------------------------------------------------------------------------------------


def components(gram, n_train, k):
    """The k strongest components of everyone, (people, k), from the products between everyone and the training people; learned on the training people, who have length 1 in each."""
    own = gram[:n_train].mean(1)
    centred = gram - gram.mean(1, keepdims=True) - own[None] + own.mean()
    lam, vec = np.linalg.eigh((centred[:n_train] + centred[:n_train].T) / 2)
    return centred @ vec[:, ::-1][:, :k] / lam[::-1][:k]


def shared_pairs(one, two, n_train, order=None):
    """The PAIRED pairs of directions that agree most between the two scans, learned on the training people; how far each agrees in the new ones. `order` hands the second scans to other people."""
    a, x, b, y = one[:n_train], one[n_train:], two[:n_train], two[n_train:]
    if order is not None:
        b, y = b[order[0]], y[order[1]]
    u, _, v = np.linalg.svd(a.T @ b)
    p, q = x @ u[:, :PAIRED], y @ v.T[:, :PAIRED]
    p, q = p - p.mean(0), q - q.mean(0)
    return (p * q).sum(0) / np.sqrt((p**2).sum(0) * (q**2).sum(0))


def left_out(kernel, y):
    """Squared errors for each column of y, every person read by a kernel ridge with an intercept fitted without them (exact); the smallest over the strengths."""
    n = len(kernel)
    keep = np.eye(n) - 1 / n
    lam, vec = np.linalg.eigh(keep @ kernel @ keep)
    lam, y = np.maximum(lam, 0), y - y.mean(0)
    turned, best = vec.T @ y, np.full(y.shape[1], np.inf)
    for a in HOLD * lam.sum() / n:
        w = lam / (lam + a)
        best = np.minimum(best, (((y - vec @ (w[:, None] * turned)) / (1 - 1 / n - vec**2 @ w)[:, None]) ** 2).sum(0))
    return best


def reads_code(parts, code, orders):
    """R2 of the code's numbers (mean over them) in people no network was trained on, each read by a fit on the others: a straight line and a curve, on the strongest 5 to 100 components at equal spread.
    Settings are chosen for each number on the same errors; `orders` hand the numbers to other people and show what that alone gives."""
    y = np.concatenate([code] + [code[o] for o in orders], axis=1)
    best = {r: np.full(y.shape[1], np.inf) for r in READERS}
    for k in dict.fromkeys(min(c, parts.shape[1]) for c in COUNTS):
        x = parts[:, :k] - parts[:, :k].mean(0)
        x = x / x.std(0)
        g = x @ x.T
        d = np.maximum(np.diag(g)[:, None] + np.diag(g)[None] - 2 * g, 0)
        middle = np.median(d[np.triu_indices(len(d), 1)])
        best["line"] = np.minimum(best["line"], left_out(g, y))
        for w in WIDTHS:
            best["curve"] = np.minimum(best["curve"], left_out(np.exp(-d / (2 * w * middle)), y))
    nothing = ((y - y.mean(0)) ** 2).sum(0) * (len(y) / (len(y) - 1)) ** 2  # each person read by the mean of the others
    r2 = {r: (1 - e / nothing).reshape(1 + len(orders), -1).mean(1) for r, e in best.items()}
    return {**{r: float(v[0]) for r, v in r2.items()}, **{f"{r}, shuffled": float(v[1:].mean()) for r, v in r2.items()}}


# --- one region ----------------------------------------------------------------------------------------------------


def first_code(adni, g):
    """The first network's numbers for this region at its stopping point, (2, people, 32) a split; the joined file must hold the same."""
    i, stop = REGIONS.index(g), json.loads((adni / f"stage330/curves/F16_{g}_s42.json").read_text())["stop"]
    out = {}
    with np.load(adni / f"stage330/exports/{FIRST.format(g=g)}_step{stop:05d}.npz") as d, np.load(adni / "stage330/joined/F16_s42.npz") as j:
        for s in SPLITS:
            if not np.array_equal(d[f"ids_{s}"].astype(str), j[f"ids_{s}"].astype(str)) or not np.array_equal(d[f"code_{s}"], j[f"code_{s}"][:, :, i * UNITS : (i + 1) * UNITS]):
                raise SystemExit(f"REFUSED: {g}: the joined code is not this network's at step {stop}")
            if not np.array_equal(d[f"ids_{s}"].astype(str), np.load(adni / f"bank_n4_192/{s}_ids.npy", allow_pickle=True).astype(str)):
                raise SystemExit(f"REFUSED: {g}: the code holds other {s} people than the scans")
            out[s] = d[f"code_{s}"].astype(np.float64)
    return out


def region_scans(adni, g, view, sizes):
    """Everyone's scan inside the region, training people first."""
    _, mask = W.region_mask(16, g)
    inside, parts = mask[W.box_of(mask)], []
    for s in SPLITS:
        x = np.load(W.cut_file(adni / "stage330/boxes", 16, g, s, view))
        if x.shape != (sizes[s], *inside.shape) or x[:, ~inside].any():
            raise SystemExit(f"REFUSED: the cut of {g} {s} {view} is {x.shape}, or not zero outside the region")
        parts.append(x[:, inside])
    return np.concatenate(parts), inside


def whole(path, save):
    """A file has its final name only once it is whole."""
    new = path.with_name(f".{os.getpid()}.{path.name}")
    save(new)
    os.replace(new, path)


def measure(adni, out, g):
    """The patterns of this region, what the two scans' leftovers share, and what they still say about the first code."""
    done = out / f"regions/{g}.json"
    if done.exists():
        return
    t0, code = time.time(), first_code(adni, g)
    sizes = {s: code[s].shape[1] for s in SPLITS}
    n_train, new, rng = sizes["train"], sizes["val"] + sizes["test"], np.random.default_rng([392, REGIONS.index(g)])
    k = min(COMPONENTS, n_train // 4)
    orders = [rng.permutation(new) for _ in range(ORDERS)]
    report, parts = {"region": g, "people": [n_train, new]}, {}
    for v, view in enumerate(VIEWS):
        scans, _ = region_scans(adni, g, view, sizes)
        numbers = np.concatenate([code[s][v] for s in SPLITS])
        fit = learned(scans, numbers[:n_train], n_train)
        gram, along, raw = np.zeros((len(scans), n_train)), np.zeros((len(scans), len(fit["patterns"]))), 0.0
        for at, z in columns(scans):
            raw, z = raw + float((z[:n_train] ** 2).sum()), z - fit["mean"][at]
            gram, along = gram + z @ z[:n_train].T, along + z @ fit["patterns"][:, at].T
        left = gram - along @ along[:n_train].T
        parts["scans", view], parts["leftovers", view] = components(gram, n_train, k), components(left, n_train, k)
        report[view] = {"voxels": scans.shape[1], "share left": float(np.trace(left[:n_train]) / np.trace(gram[:n_train])), "size": float(np.sqrt(raw / np.trace(left[:n_train]))),
                        "reads the first code": {x: reads_code(parts[x, view][n_train:], numbers[n_train:], orders) for x in KINDS}}
        whole(out / f"fits/{g}_{view}_all.npz", lambda f: np.savez(f, **{**fit, "images": fit["images"].astype(np.float32)}))
        del scans, fit
    mixed = [(rng.permutation(n_train), rng.permutation(new)) for _ in range(SHUFFLES)]
    report["agreement"] = {}
    for x in KINDS:
        r = shared_pairs(parts[x, "t1"], parts[x, "flair"], n_train)
        chance = [shared_pairs(parts[x, "t1"], parts[x, "flair"], n_train, m) for m in mixed]
        report["agreement"][x] = {"mean": float(r.mean()), "shuffled, means": [float(c.mean()) for c in chance], "pairs at .3": int((r >= AGREE).sum()), "shuffled, most pairs at .3": max(int((c >= AGREE).sum()) for c in chance), "pairs": r.tolist()}
    whole(done, lambda f: f.write_text(json.dumps(report, indent=1)))
    print(f"REGION {g}: {time.time() - t0:.0f} s", flush=True)


def choose(out):
    """The word: TRAIN if in enough regions the leftovers of the two scans agree more in new people than after every shuffle of people. Everything else is described."""
    r = [json.loads((out / f"regions/{g}.json").read_text()) for g in REGIONS]
    above = {x: sum(q["agreement"][x]["mean"] > max(q["agreement"][x]["shuffled, means"]) for q in r) for x in KINDS}
    word = "TRAIN" if above["leftovers"] >= ENOUGH else "STOP"
    reads = {x: {k: float(np.mean([q[v]["reads the first code"][x][k] for q in r for v in VIEWS])) for k in r[0]["t1"]["reads the first code"][x]} for x in KINDS}
    whole(out / "check.json", lambda f: f.write_text(json.dumps({"word": word, "regions above every shuffle": above, "described: R2 of the first code, new people": reads, "regions": r}, indent=1)))
    print("          mean agreement of the 32 pairs in new people      pairs at .3        share left   the first code read (better reader)")
    print("region    scans  leftovers  shuffled, highest       scans  leftovers    T1  FLAIR      scans  leftovers")
    for q in r:
        s, a = (q["agreement"][x] for x in KINDS)
        best = [max(np.mean([q[v]["reads the first code"][x][k] for v in VIEWS]) for k in READERS) for x in KINDS]
        print(f"{q['region']:9s} {s['mean']:.3f}  {a['mean']:9.3f}  {max(a['shuffled, means']):17.3f} {s['pairs at .3']:11d}  {a['pairs at .3']:9d}  {q['t1']['share left']:5.2f}  {q['flair']['share left']:5.2f}  {best[0]:9.2f}  {best[1]:9.2f}")
    for x, v in reads.items():
        print(f"described: the first code read from {x} (mean R2, new people): " + ", ".join(f"{k} {n:.3f}" for k, n in v.items()))
    print(f"regions above every one of {SHUFFLES} shuffles: {above}; needed {ENOUGH}")
    print(f"CHECK 392: {word}, 32 patterns", flush=True)
    return word


def store(adni, out, g):
    """The leftovers of everyone, as files like stage 330's cuts; then sixteen people's a second way: the whole scan, a least-squares fit on the patterns as they came, single steps."""
    done = out / f"regions/{g}_stored.json"
    if done.exists():
        return
    code, (_, mask) = first_code(adni, g), W.region_mask(16, g)
    sizes, report = {s: code[s].shape[1] for s in SPLITS}, json.loads((out / f"regions/{g}.json").read_text())
    cuts, far, says = np.cumsum([sizes[s] for s in SPLITS])[:-1], 0.0, 0.0
    for v, view in enumerate(VIEWS):
        with np.load(out / f"fits/{g}_{view}_all.npz") as d:
            every = {k: d[k] for k in d.files}
        fit = {"mean": every["mean"], "patterns": every["patterns"], "size": report[view]["size"]}
        whole(out / f"fits/{g}_{view}.npz", lambda f: np.savez(f, **fit))
        scans, inside = region_scans(adni, g, view, sizes)
        raw = every["images"]
        for s, rows in zip(SPLITS, np.split(scans, cuts)):
            x = np.zeros((len(rows), *inside.shape), dtype=scans.dtype)
            for a in range(0, len(rows), 32):
                z = leftover(rows[a : a + 32], fit)
                if s == "train":
                    centred = code[s][v][a : a + 32] - code[s][v].mean(0)
                    says = says + centred.T @ z if a else centred.T @ z
                x[a : a + 32, inside] = z
            if not np.isfinite(x).all():
                raise SystemExit(f"{g} {s} {view}: a leftover is not finite")
            if s == "train":  # the largest correlation, as a share of the leftovers' spread, between a number of the first code and a voxel's leftover
                spread = np.sqrt((x[:, inside].astype(np.float64) ** 2).mean())
                report[view]["largest slope of a voxel on a number of the first code"] = float(np.abs(says / len(rows) / code[s][v].std(0)[:, None]).max() / spread)
            if s != "test":
                scan = np.load(adni / f"bank_n4_192/{s}_{view}.npy", mmap_mode="r")
                for i in np.unique(np.linspace(0, len(rows) - 1, 8).astype(int)):
                    y = np.asarray(scan[i], dtype=np.float64)[mask] - fit["mean"]
                    want = (y - np.linalg.lstsq(raw.T, y, rcond=None)[0] @ raw) * fit["size"]
                    far = max(far, float(np.abs(x[i][inside] - want).max() / want.std()))
            whole(W.cut_file(out / "boxes", 16, g, s, view), lambda f: np.save(f, x))
    if far > SECOND_WAY:
        raise SystemExit(f"{g}: the second way of working out the leftovers differs by {far:.1e} of their spread")
    if max(report[v]["largest slope of a voxel on a number of the first code"] for v in VIEWS) > NOTHING:
        raise SystemExit(f"{g}: the first code still predicts the leftovers of the training people")
    whole(done, lambda f: f.write_text(json.dumps({"region": g, "second way, largest distance": far, **{v: report[v]["largest slope of a voxel on a number of the first code"] for v in VIEWS}})))
    print(f"STORED {g}: second way within {far:.1e}; largest slope on the first code {max(report[v]['largest slope of a voxel on a number of the first code'] for v in VIEWS):.1e}", flush=True)


def leftovers(a):
    from joblib import Parallel, delayed

    adni, out = Path(a.adni), Path(a.out)
    for f in ("boxes", "fits", "regions"):
        (out / f).mkdir(parents=True, exist_ok=True)
    Parallel(n_jobs=a.jobs)(delayed(measure)(adni, out, g) for g in REGIONS)
    if choose(out) == "TRAIN":
        Parallel(n_jobs=a.jobs)(delayed(store)(adni, out, g) for g in REGIONS)
        print("LEFTOVERS", len(list((out / "boxes").glob("[!.]*.npy"))), "files", flush=True)


# --- training on the leftovers ----------------------------------------------------------------------------------------


def check(bank_class, root, root_2mm, t1key, device, cuts, g):
    """Gate M on 16 people: the windows hold the leftovers worked out afresh from the whole scans, and zeros outside the region; the region is the same tissue as in the 2 mm scans (stage 330's)."""
    import torch

    people, lowest, empty, far = 0, 1.0, 0, 0.0
    mask, coarse = bank_class.mask, bank_class.coarse
    at = tuple(torch.as_tensor(np.argwhere(mask).T - np.array([[s.start - p.start] for s, p in zip(bank_class.box, bank_class.place)])))
    outside = torch.ones((bank_class.edge,) * 3, dtype=torch.bool)
    outside[at] = False
    for split in ("train", "val"):
        ids = [np.load(f"{r}/{split}_ids.npy", allow_pickle=True).astype(str) for r in (root, root_2mm)]
        if not np.array_equal(*ids):
            raise SystemExit(f"REFUSED: gate M: the 1 mm and 2 mm banks hold other {split} people")
        bank = bank_class(root, split, t1key, None, False, real=True)
        rows = np.unique(np.linspace(0, len(bank) - 1, 8).astype(int))[::-1].copy()
        ours = bank.images(rows, device)[:, 0].cpu()
        for v, name in enumerate((t1key, "flair")):
            with np.load(Path(cuts).parent / f"fits/{g}_{name}.npz") as d:
                fit = {k: d[k] for k in d.files}
            whole, small = (np.load(f"{r}/{split}_{name}.npy", mmap_mode="r") for r in (root, root_2mm))
            for k, row in enumerate(rows):
                window, scan = ours[v * len(rows) + k], np.asarray(whole[row])
                want = leftover(scan[mask][None], fit)[0]
                step = np.spacing(np.abs(want).astype(scan.dtype)).astype(np.float64)
                far = max(far, float((np.abs(window[at].numpy() - want) / step).max()))
                if not far <= 0.6 or window[outside].any():
                    raise SystemExit(f"REFUSED: gate M fails on {split} {name}: the window is not this person's leftover ({far:.1f} rounding steps)")
                a, b = W.block_means(np.roll(scan, tuple(-o for o in W.OFFSETS), axis=(0, 1, 2)))[coarse], np.asarray(small[row], dtype=np.float32)[coarse]
                brain = b != 0
                if brain.sum() < 100:
                    empty += 1
                    continue
                lowest = min(lowest, float(np.corrcoef(a[brain], b[brain])[0, 1]))
        people += len(rows)
    if empty > W.FEW:
        raise SystemExit(f"REFUSED: gate M: {empty} of {2 * people} scans hold no brain in the region")
    if not lowest >= W.SAME_TISSUE:
        raise SystemExit(f"REFUSED: gate M: the region is other tissue than in the 2 mm scans (r {lowest:.3f})")
    print(f"input of {g}: the leftovers of stage 392, not the scans; within {far:.2f} rounding steps of the leftovers worked out afresh", flush=True)
    return people, lowest, empty


def main():
    have = hashlib.sha256(Path(W.__file__).read_bytes()).hexdigest()[:12]
    if have != WINDOW_SHA:
        raise SystemExit(f"REFUSED: window330.py is {have}, not {WINDOW_SHA}")
    if sys.argv[1] in ("train", "export"):
        arm, g, cuts = sys.argv[2:5]
        if arm != "F16" or not (Path(cuts).parent / f"fits/{g}_t1.npz").exists():
            raise SystemExit("REFUSED: arm F16, with CUTS the folder of the leftovers")
        W.check, W.TRAINER_SHA = (lambda *a: check(*a, cuts, g)), TRAINER_SHA
        return W.main()
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("leftovers",))
    p.add_argument("adni")
    p.add_argument("out")
    p.add_argument("--jobs", type=int, default=4)
    return leftovers(p.parse_args())


if __name__ == "__main__":
    sys.exit(main())
