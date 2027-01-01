"""Stage 374: read every cube from every code of a set (no judging here; judge374.py does that).
python score374.py SET N OUT [WORKERS]     SET: A, C1, C2, C3; N: 1000 or 431
OUT.npz holds, per source scan v: {v}_x, {v}_y (runs, 1 + resamples, cubes); {v}_xref (runs, 3 flows, 1 + resamples, cubes); in A also {v}_yref; with N = 1000 {v}_bent, {v}_xown, {v}_yown (own scan, all people only), {v}_shuffled, {v}_gain (what the scan's 64 plain patterns add to the true factors)."""
import json, sys, time
from pathlib import Path
import numpy as np
import bends374
import patch374 as P
import sets374 as S


def people(n):
    return np.arange(1000) if n == 1000 else np.sort(np.random.default_rng([374, n]).choice(1000, n, replace=False))


def checked(path, bank, names, zc):
    """The bundle's two codes, once its people, factors and training length are the ones expected."""
    d = np.load(path, allow_pickle=True); m = json.loads(str(d["meta"]))
    assert m["content_factor_names"] == names and m["step"] == 20000 and not m["untrained"], path
    assert np.allclose(d["z_content"], zc, atol=1e-6), (path, "other people or another order")
    return {v: d[S.KEYS[v]].astype(np.float64) for v in S.SOURCES}, (m["factor_digest"], m["generator_digest"])


def targets(bank, use):
    y = {}
    for v in ("t1_04", "flair"):
        tr = np.load(bank / f"train_{v}.npy", mmap_mode="r"); kept = P.brain(tr)
        y[v] = P.summarise(np.load(bank / f"test_{v}.npy", mmap_mode="r"), kept, P.patterns(tr, kept)).astype(np.float64)[use]
    return y


def plain(bank, v, use, k=64):
    """The scan's k strongest patterns (over the training people), for the people read."""
    tr = np.load(bank / f"train_{v}.npy", mmap_mode="r").reshape(2000, -1).astype(np.float32); m = tr.mean(0); tr = tr - m
    lam, u = np.linalg.eigh((tr @ tr.T).astype(np.float64)); u = u[:, ::-1][:, :k] / np.sqrt(lam[::-1][:k])
    return (np.load(bank / f"test_{v}.npy", mmap_mode="r").reshape(1000, -1).astype(np.float32)[use] - m) @ (tr.T @ u.astype(np.float32))


def factors(bank, spec):
    import bank as B
    c = list(B.CAUSAL_FACTORS)
    if "spot" in spec["names"]:
        c = c[:3] + [json.loads((bank / "bank283.json").read_text())["spot"]["latent_column"]] + c[3:]
    return np.load(bank / "test_zc.npy").astype(np.float64)[:, c]


def main(name, n, out, workers=8):
    t0, n = time.time(), int(n); spec = S.spec(name); bank = Path(spec["bank"]); use = people(n); full = n == 1000
    zc = factors(bank, spec); codes, digests = {}, set()
    for side in "xy":
        for run, p in spec[side]:
            codes[run], d = checked(p, bank, spec["names"], zc); digests.add(d)
    assert len(digests) == 1, "the codes come from different sets of people"
    X, Y = [r for r, _ in spec["x"]], [r for r, _ in spec["y"]]
    jobs = [(v, r, j) for v in S.SOURCES for r in X + (Y if name == "A" else []) for j in range(4 if full and r in X else 3)]
    key = lambda v, r, j: [374, 9, S.SOURCES.index(v), sum(map(ord, name)), int(r.split("s")[-1]), int(r in Y), j]
    b = dict(zip(jobs, bends374.run([(codes[r][v][use], key(v, r, j)) for v, r, j in jobs], int(workers))))
    print("bends: strength %.2f to %.2f, recovery %.3f to %.3f, way back within %.0e; %.0f s" % (*[f(q[0] for q in b.values()) for f in (min, max)], *[f(q[1] for q in b.values()) for f in (min, max)], max(q[2] for q in b.values()), time.time() - t0), flush=True)
    from fast374 import read
    y, w, res = targets(bank, use), P.weights(n), {}
    def sc(c, scan, ww=w):
        return P.scores(y[scan], read(c, y[scan].reshape(n, -1)).reshape(y[scan].shape), ww)
    for v in S.SOURCES:
        to, own = S.TARGET[v], S.TARGET[S.SOURCES[1 - S.SOURCES.index(v)]]
        bent = lambda r, j: P.bend(codes[r][v][use], b[v, r, j][0], key(v, r, j))[0]
        for side, runs in (("x", X), ("y", Y)):
            res[f"{v}_{side}"] = np.array([sc(codes[r][v][use], to) for r in runs])
            if side == "x" or name == "A":
                res[f"{v}_{side}ref"] = np.array([[sc(bent(r, j), to) for j in range(3)] for r in runs])
            if full:
                res[f"{v}_{side}own"] = np.array([sc(codes[r][v][use], own, w[:1])[0] for r in runs])
        if full:
            res[f"{v}_bent"] = np.array([sc(bent(r, 3), to) for r in X])
            res[f"{v}_shuffled"] = sc(codes[X[0]][v][np.random.default_rng(5).permutation(n)], to, w[:1])[0]
            f = read(zc[use], y[to].reshape(n, -1)).reshape(y[to].shape); left = y[to] - f; pc = plain(bank, own, use)
            p = read(pc, left.reshape(n, -1)).reshape(left.shape); one = w[:1]
            res[f"{v}_true"] = P.scores(y[to], f, one)[0]; res[f"{v}_gain"] = P.scores(y[to], f + p, one)[0] - res[f"{v}_true"]; res[f"{v}_plain"] = sc(pc, to, one)[0]
        print(name, n, v, "read; %.0f s" % (time.time() - t0), flush=True)
    np.savez(out, X=X, Y=Y, bends=np.array([b[j][:3] for j in jobs]), jobs=np.array(["|".join(map(str, j)) for j in jobs]), **res)
    print("DONE", out, "%.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
