"""One CPU job on the saved ADNI codes. Publish only checked aggregate scores."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import adni_anchors as A
import bias304 as F
import both304 as B
import code_to_code as T
import core281 as C
import ways323 as M

HERE = Path(__file__).resolve().parent
CODES = json.loads((HERE / "codes396.json").read_text())
MEASURES = json.loads((HERE / "measures371.json").read_text())["measures"]
NAMES = [m["name"] for m in MEASURES]
KINDS = ("R1", "P1t")
SEEDS = ("42", "1", "2")
MODES = ("average", "both", "T1", "FLAIR")
MAIN = (0, 1)
N_CHUNKS = 18
TRAIN, OTHER, PEOPLE, HELD, WIDTH = 1121, 431, 982, 272, 512
TOL = 1e-5
DATA = None


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save(path, **stats):
    for key, a in stats.items():
        require(np.isfinite(a).all(), "nonfinite " + key)
    tmp = path.with_suffix(".new")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **stats)
    os.replace(tmp, path)


def codefiles(adni):
    files = {}
    for k in KINDS:
        for seed, step in zip(SEEDS, (16000, 10000, 12000)):
            spec = CODES[k][seed]
            p = adni / spec["file"]
            require(hashlib.sha256(p.read_bytes()).hexdigest()[:12] == spec["sha"], "code checksum")
            with np.load(p) as d:
                require(
                    step == spec["step"] == int(json.loads(str(d["meta"]))["step"]), "wrong training step"
                )
            files[k + "_s" + seed] = str(p)
    reps, ids = A.representations(files, {}, [], None)
    require(tuple(map(len, ids)) == (TRAIN, OTHER), "bank size")
    require(len(set(np.concatenate(ids))) == TRAIN + OTHER, "repeated bank ID")
    for r in reps.values():
        require(
            r[1] == WIDTH and r[3].shape == (2, TRAIN, WIDTH) and r[4].shape == (2, OTHER, WIDTH), "shape"
        )
        require(np.isfinite(r[3]).all() and np.isfinite(r[4]).all(), "nonfinite inputs")
    return reps, ids


def block(rep, mode):
    if mode == "average":
        # pairs328.averaged. No run alignment. The two scans are aligned within this run only.
        return sum(T.standardize(np.asarray(rep[3][v], float), C.bank_rows(rep, v))[1] for v in (0, 1)) / 2
    return B.block(rep, mode)


def inputs(adni, out):
    reps, ids = codefiles(adni)
    paths = SimpleNamespace(
        anchors=str(adni / "stage105/anchors.csv"),
        freesurfer=str(adni / "stage138/freesurfer.csv"),
        manifest=str(adni / "bank_n4_64/manifest.csv"),
    )
    names, rows, y, cov, seed = B.table("whole", ids, paths)
    require(len(names) == len(set(names)) == 253 and set(names) == set(NAMES) and cov is None, "measure list")
    held = rows >= TRAIN
    require(len(rows) == PEOPLE and held.sum() == HELD and np.all(np.diff(rows) > 0), "row counts")
    require(np.array_equal(np.sort(np.concatenate(T.fold_list(len(rows)))), np.arange(PEOPLE)), "folds")
    y = np.array(y[:, [names.index(x) for x in NAMES]], float)
    require(np.isfinite(y).all() and (y[held].std(0) > 0).all(), "missing or constant measures")
    x = {}
    for i, k in enumerate(KINDS):
        for j, mode in enumerate(MODES):
            singles = [block(reps[k + "_s" + s], mode)[rows] for s in SEEDS]
            for r, v in enumerate(singles + [np.hstack(singles)]):
                x[i, j, r] = v
    return SimpleNamespace(adni=adni, out=out, y=y, held=held, seed=seed, w=F.weights(HELD, seed), x=x)


def predictions(x, y):
    return C.cross_predict(x, y, T.fold_list(len(x)), F.reader)[1]["kernel"]


def one_read(job):
    i, j, r = job
    d = DATA
    x = d.x[job]
    inner = None
    if j < 2:
        # No outer test labels enter this comparison between representations.
        train = ~d.held
        inner = A.r2(d.y[train], predictions(x[train], d.y[train]))
    pred = predictions(x, d.y)[d.held]
    shuffled = None
    if j == MAIN[i] and r == 3:
        perm = np.random.default_rng(396).permutation(len(x))
        shuffled = A.r2(d.y[d.held], predictions(x[perm], d.y)[d.held])
    return job, pred, inner, shuffled


def reading(pool):
    d = DATA
    truth = d.y[d.held]
    train = np.empty((2, 2, 4, len(NAMES)))
    scores = np.empty((2, 4, 4, len(d.w), len(NAMES)))
    votes = np.empty((2, len(d.w), len(NAMES)))
    null = np.empty((2, len(NAMES)))
    preds = {}
    for key, p, inner, shuffled in pool.imap_unordered(one_read, sorted(d.x)):
        i, j, r = key
        scores[key] = 1 - F.unread(d.w, truth, p)
        if inner is not None:
            train[key] = inner
        if shuffled is not None:
            null[i] = shuffled
        if j == MAIN[i] and r < 3:
            preds[i, r] = p
    worst = 0.0
    for i, k in enumerate(KINDS):
        votes[i] = 1 - F.unread(d.w, truth, np.mean([preds[i, r] for r in range(3)], axis=0))
        for j, mode in enumerate(MODES):
            fn = d.adni / f"stage313/score/parts/read_{k}_{mode}.npz"
            with np.load(fn) as a:
                names = a["names"].tolist()
                require(
                    int(a["held"]) == HELD and len(names) == len(NAMES) and set(names) == set(NAMES),
                    "reference",
                )
                idx = [names.index(x) for x in NAMES]
                require(a["r2"].shape == (3, len(NAMES)), "reference scores")
                worst = max(worst, abs(scores[i, j, :3, 0] - a["r2"][:, idx]).max())
    require(worst <= TOL, "single readings do not repeat")
    require(null.mean(1).max() <= 0.02, "shuffled reading")
    save(d.out / "reading.npz", scores=scores, train=train, votes=votes, null=null, repeat=worst)
    print("READING PASSED", flush=True)


def chunk_indices(chunk):
    return [j for j, m in enumerate(MEASURES) if m["chunk"] == chunk]


def part_path(d, i, r, chunk):
    return d.out / "parts" / f"{i}_{r}_{chunk}.npz"


def one_bias(job):
    i, r, chunk = job
    d = DATA
    path = part_path(d, *job)
    if not path.exists():
        idx = chunk_indices(chunk)
        names = [NAMES[j] for j in idx]
        x = d.x[i, MAIN[i], r]
        price, unread, bias, _ = M.estimate(x, d.y[:, idx], names, d.held, d.seed)
        save(path, bias=bias[M.WAYS.index(M.GENTLE)], price=price, reading=1 - unread[0])
    return job


def bias(pool):
    d = DATA
    (d.out / "parts").mkdir(exist_ok=True)
    todo = [(i, r, c) for c in range(N_CHUNKS) for r in (3, 0, 1, 2) for i in range(2)]
    for n, _ in enumerate(pool.imap_unordered(one_bias, todo), 1):
        if n % 12 == 0:
            print("BIAS PARTS", n, "of", len(todo), flush=True)
    scores = np.empty((2, 4, len(d.w), len(NAMES)))
    price = np.empty((len(d.w), len(NAMES)))
    with np.load(d.out / "reading.npz") as f:
        read = f["scores"]
    dr = dp = db = 0.0
    for c in range(N_CHUNKS):
        idx = chunk_indices(c)
        for i, k in enumerate(KINDS):
            for r in range(4):
                with np.load(part_path(d, i, r, c)) as p:
                    if i == r == 0:
                        price[:, idx] = p["price"]
                    dp = max(dp, abs(price[:, idx] - p["price"]).max())
                    dr = max(dr, abs(read[i, MAIN[i], r, 0, idx] - p["reading"]).max())
                    scores[i, r][:, idx] = p["bias"]
            if c < 6:
                mode = ("average", "side")[i]
                path = d.adni / f"stage328/parts/bias_{k}_{mode}_{c}of6.npz"
                with np.load(path) as a:
                    require(
                        a["labels"].tolist() == [k + "_s" + s for s in SEEDS] and int(a["held"]) == HELD,
                        "old runs",
                    )
                    require(a["names"].tolist() == [NAMES[j] for j in idx], "old measures")
                    old = a["bias"][:, a["ways"].tolist().index(M.GENTLE)]
                    require(old.shape == (3, len(d.w), len(idx)), "bias reference shape")
                    db = max(db, abs(scores[i, :3][:, :, idx] - old).max())
                    dp = max(dp, abs(price[:, idx] - a["price"]).max())
    require(dp <= 1e-9 and dr <= TOL and db <= TOL, "bias gate")
    save(d.out / "bias.npz", scores=scores, price=price, repeat=db, unadjusted_check=dp, reading_check=dr)
    print("BIAS PASSED", flush=True)


def run(data, jobs):
    global DATA
    DATA = data
    with mp.get_context("fork").Pool(jobs) as pool:
        if not (data.out / "reading.npz").exists():
            reading(pool)
        bias(pool)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("adni", type=Path)
    parser.add_argument("--jobs", type=int, default=16)
    args = parser.parse_args()
    out = args.adni / "stage396"
    out.mkdir(exist_ok=True)
    loaded = inputs(args.adni, out)
    print("INPUTS PASSED", flush=True)
    run(loaded, args.jobs)
