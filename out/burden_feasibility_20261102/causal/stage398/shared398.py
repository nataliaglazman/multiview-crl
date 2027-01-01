"""Stage 398, ADDENDUM.md point 5 (described only): small windows, their loudest patterns and the ones T1 and FLAIR share.   shared398.py numbers | read      -> shared.npz, shared.json"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
sys.path[:0] = [str(S.parent / "stage302"), str(S.parent / "stage326")]
from loud398 import OLD, SEEDS, VIEWS  # noqa: E402

SIDE, TOP, KEEP, LEAST = 16, 64, 8, 200


def patterns(x):
    """The loudest patterns of x (people x voxels), and the mean: everything from these people."""
    from scipy.linalg import eigh
    m = x.mean(0, dtype=np.float64).astype(np.float32)
    y = x - m
    n = len(y)
    lam, u = eigh((y @ y.T).astype(np.float64), subset_by_index=[n - TOP, n - 1])
    lam, u = lam[::-1], u[:, ::-1]
    if lam[-1] < 1e-7 * lam[0]:
        raise SystemExit("a cube has fewer than 64 patterns")
    return m, (y.T @ (u / np.sqrt(lam)).astype(np.float32)), np.sqrt(lam / n)


def match(a, b):
    """Canonical correlation of two sets of unit-spread, uncorrelated numbers (people x 64)."""
    u, c, vt = np.linalg.svd(a.T @ b / len(a))
    return u[:, :KEEP], vt[:KEEP].T, c[:KEEP]


DRAWS = {f"draw{s}": np.sort(np.random.default_rng([398, 5, s]).permutation(2000)[:1121]) for s in range(5)}
MIXES = {f"mixed{s}": np.random.default_rng([398, 6, s]).permutation(2000) for s in range(3)}


def fit(train, test, people=slice(None)):
    """Each scan type's patterns -> (training numbers at unit spread, test numbers at natural size, at unit spread)."""
    out = {}
    for v in VIEWS:
        m, w, sd = patterns(train[v][people])
        z = ((test[v] - m) @ w).astype(np.float64)
        out[v] = ((train[v][people] - m) @ w / sd).astype(np.float64), z, z / sd
    return out


def share(f, partner=slice(None)):
    a, b = f["T1"][0], f["FLAIR"][0][partner]
    left, right, c = match(a, b)
    codes = {"T1": f["T1"][2] @ left, "FLAIR": f["FLAIR"][2] @ right}
    of = lambda x, y: [float(np.corrcoef(x[:, q], y[:, q])[0, 1]) for q in range(KEEP)]
    assert np.allclose(of(a @ left, b @ right), c, atol=1e-3), "the match is not what the formula says"
    return codes, (c.tolist(), of(codes["T1"], codes["FLAIR"]))


def cube(job):
    """One window -> None if too empty, else name -> (codes, match)."""
    import quiet398 as Q
    from threadpoolctl import threadpool_limits
    step, i, j, k = job
    data = [{v: np.asarray(np.load(Q.OLD / f"{split}_{f}.npy", mmap_mode="r")[:, i:i + SIDE, j:j + SIDE, k:k + SIDE], dtype=np.float32).reshape(-1, SIDE**3) for v, (f, _) in VIEWS.items()} for split in ("train", "test")]
    on = {v: x.max(0) != x.min(0) for v, x in data[0].items()}
    if min(o.sum() for o in on.values()) < LEAST:
        return job, None
    train, test = ({v: x[:, on[v]] for v, x in d.items()} for d in data)
    with threadpool_limits(limits=1):
        f = fit(train, test)
        out = {f"loudest{step}": ({v: f[v][1][:, :KEEP] for v in VIEWS}, None), f"shared{step}": share(f)}
        if step == 16:
            out |= {name: share(f, partner) for name, partner in MIXES.items()}
            out |= {name: share(fit(train, test, people)) for name, people in DRAWS.items()}
    return job, out


def numbers():
    t0 = time.time()
    for step in (16, 8):
        grid = range(0, 64 - SIDE + 1, step)
        with ProcessPoolExecutor(4) as pool:
            rows = [r for r in pool.map(cube, [(step, i, j, k) for i in grid for j in grid for k in grid]) if r[1]]
        names = list(rows[0][1])
        out = {f"{n}|{v}": np.concatenate([r[1][n][0][v] for r in rows], 1) for n in names for v in VIEWS}
        out["places"] = np.array([r[0][1:] for r in rows])
        print(f"{time.time() - t0:5.0f} s step {step}: {len(rows)} cubes of {len(grid)**3}, {out[f'shared{step}|T1'].shape[1]} numbers a scan type")
        for n in names[1:]:
            p = np.array([r[1][n][1] for r in rows])     # cube x (training, new) x pair
            print(f"  {n}: match of pairs 1 and 8, median over cubes: training people {np.median(p[:, 0, 0]):.2f} {np.median(p[:, 0, 7]):.2f}, new people {np.median(p[:, 1, 0]):.2f} {np.median(p[:, 1, 7]):.2f}", flush=True)
        np.savez(S / f"shared{step}.npz", **out)
    print("NUMBERS DONE", flush=True)


def one(job):
    import read326 as W
    from threadpoolctl import threadpool_limits
    name, scan, seed = job
    file = "shared8.npz" if name.endswith("t8") or name.endswith("d8") else "shared16.npz"
    with threadpool_limits(limits=1), np.load(S / file) as z, np.load(OLD.format(seed or 6), allow_pickle=True) as b:
        own, code = b["z_own"].astype(float), b[f"emb_view{VIEWS[scan][1]}"].astype(float)
        x = z[f"{name.removeprefix('rows ')}|{scan}"].astype(float)
        k = x.shape[1]
        x = x @ np.linalg.qr(np.random.default_rng(398).standard_normal((k, k)))[0]
        if name.startswith("rows "):
            x = x[np.random.default_rng(1).permutation(len(x))]
        return job, [float(v) for v in (W.read(np.c_[x, code], own, [k, 11]) if seed else W.read(x, own, [k]))]


def read():
    with np.load(OLD.format(6), allow_pickle=True) as b:
        names = json.loads(str(b["meta"]))["content_factor_names"]
    jobs = [(n, v, 0) for n in ("shared16", "loudest16", *(f"mixed{s}" for s in range(3)), "rows shared16", *(f"draw{s}" for s in range(5))) for v in VIEWS]
    jobs += [(n, v, s) for n in ("shared16", "loudest16") for s in SEEDS for v in VIEWS]
    t0, got = time.time(), {}
    with ProcessPoolExecutor(2) as pool:
        for job, r in pool.map(one, jobs):
            got[job] = r
            print(f"{time.time() - t0:5.0f} s {job[0]:14s} {job[1]:5s} code {job[2]}: " + " ".join(f"{n} {v:.2f}" for n, v in zip(names, r)), flush=True)
            (S / "shared.json").write_text(json.dumps({"names": names, "rows": [[*j, v] for j, v in got.items()]}) + "\n")
    print("SHARED DONE")


if __name__ == "__main__":
    {"numbers": numbers, "read": read}[sys.argv[1]]()
