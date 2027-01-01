"""Stage 369, check 6 and the pieces.   python test369.py pieces WORK      WORK from "hip369.py mock"
                                       python test369.py worlds TMP --seeds 20    # the three worlds again and again, straight line only, fewer draws
                                       python test369.py answer CASE RESULT.json COUNT.txt   # the whole program on one world"""
import sys
from pathlib import Path

import numpy as np

import adni360 as A
import core360 as M
import hip369 as H

D = A.D
WANT = {"even": (None, "HELD BUT BURIED"), "shared": ("SPECIAL TO THE HIPPOCAMPUS", "NOT HELD"), "notspecial": ("NOT SPECIAL", None)}


def pieces(work):
    with np.load(Path(work) / "data.npz") as d:
        D.update({k: d[k] for k in d.files})
    rng, z = np.random.default_rng(1), D["z"]
    n = len(z)
    # one number: my test is stage 360's whole() on it
    same = []
    for i in range(300):
        k = rng.choice(n, 400, replace=False)
        cov, x = rng.normal(size=(400, 2)), z[k][:, [i % 12]] + 0.0
        t = (rng.random(400) < 1 / (1 + np.exp(-0.25 * x[:, 0]))).astype(float)
        lab, left = M.left_labels(rng, t, cov), M.without(cov, x)[0]
        q = np.abs(lab @ left)[:, 0]
        same.append((M.whole(left, lab, 1.0)[0], (q >= q[0] * (1 - 1e-9)).mean()))
    same = np.array(same)
    assert np.allclose(same[:, 0], same[:, 1]) and 0.1 < (same[:, 0] <= 0.05).mean() < 0.95
    # the coefficient is that of a straight line on group and the things given; the parts add up; own is stage 360's own part
    t, cov = (rng.random(n) < 0.4).astype(float), rng.normal(size=(n, 3))
    b, s = H.difference(z, t, cov)
    a = np.column_stack([t, np.ones(n), cov])
    c, ss = np.linalg.lstsq(a, z, rcond=None)[:2]
    assert np.allclose(b, c[0]) and np.allclose(s, np.sqrt(ss / (n - 5)))
    p = H.split_up(z)
    assert np.allclose(p[:, :3].sum(1), z[:, 2]) and np.allclose(p[:, 2], D["own"][:, 2]) and np.allclose(p[:, 5], p[:, 2])
    assert max(abs(np.corrcoef(p[:, 0], p[:, 1])[0, 1]), abs(np.corrcoef(p[:, 1], p[:, 2])[0, 1])) < 1e-9
    # the noise gives V the reading's squared correlation, and the size of the noisy copy is what drawn noise gives on average
    r = z[:, [2]] + 1.3 * rng.normal(size=(n, 1))
    sd, q = H.noise_of(z[:, [2]], r)
    e = z[:, [2]] + sd * rng.normal(size=(n, 4000))
    assert abs(np.mean(np.corrcoef(np.column_stack([z[:, 2], e]).T)[0, 1:] ** 2) - q[0]) < 0.01
    bb, sb = H.difference(e, t - 0.3 * z[:, 2], cov)
    b1, s1 = H.difference(z[:, [2]], t - 0.3 * z[:, 2], cov)
    assert abs(np.mean(bb / sb) - b1[0] / np.hypot(s1[0], sd[0])) < 0.005
    # my straight line in people left out is stage 360's when the components are given
    x, h = np.asarray(D["y_C2_T1_42"], float), np.random.default_rng(360).permutation(n)
    out = np.zeros_like(z)
    for f in np.array_split(h, 5):
        rest = np.setdiff1d(np.arange(n), f)
        out[f] = H.line(x[rest], x[f], z[rest], False)
    assert np.allclose(1 - ((z - out) ** 2).mean(0) / z.var(0), M.reads(x, z))
    # the curved reader is the one stages 330 and 333 call
    import core281 as C
    import plain317
    import score260
    import score305 as P

    P.block_kernel, score260.CURRENT["label"] = plain317.block_kernel, "test"
    x, f = np.asarray(D["x_R1_T1_1"], float), H.folds(0, n)[0]
    rest = np.setdiff1d(np.arange(n), f)
    _, pred = C.cross_predict(x, z[:, :3], [f], P.predict_blocks([32] * 16))
    assert np.allclose(pred["kernel"][f], H.curve(x[rest], x[f], z[rest][:, :3], [32] * 16))
    print("PIECES PASS")


def world(q):
    """One made-up world, the straight line in both places, 200 draws, 200 resamples: the two verdicts."""
    case, seed, tmp = q
    work = Path(tmp) / f"{case}{seed}"
    work.mkdir(parents=True, exist_ok=True)
    H.mock(type("a", (), dict(work=work, case=case, seed=seed)))
    D.clear()
    with np.load(work / "data.npz") as d:
        D.update({k: d[k] for k in d.files if not k.startswith(("x_C2_F", "x_C2_b", "x_R1_T", "x_R1_F"))})
    (work / "data.npz").unlink()
    y, n, ks = H.targets(), len(D["z"]), H.keys()
    reads = np.zeros((len(ks), 1, n, y.shape[1]))
    for i, k in enumerate(ks):
        x = np.asarray(D[f"x_{k}"], float)
        for f in H.folds(0, n):
            rest = np.setdiff1d(np.arange(n), f)
            reads[i, 0][f] = H.line(x[rest], x[f], y[rest], True)
        D[f"y_{k}"] = D[f"y_{k}"][:, :2]  # whole codes aren't asked for here
    D["reads"], D["targets"] = reads, y
    out = {"reader": {c: ["line"] * H.m for c in H.DECIDE}, "groups": {}}
    at = {c: [ks.index(k) for k in v] for c, v in H.codes().items()}
    for g in H.MAIN:
        hit = H.found_part((g, 0, 200, False))[2]
        b = H.boot_part((g, 0, 201, False))[3]
        e = lambda x: {"point": x[0].tolist(), "lo": np.percentile(x[1:], 2.5, axis=0).tolist(), "hi": np.percentile(x[1:], 97.5, axis=0).tolist()}  # noqa: E731
        out["groups"][g] = {"found": {k: {c: (hit[k][i] / 200).tolist() for c, i in at.items()} for k in ("reading", "copy", "whole")}, "all": {"share": e(b["share"])} | {
            k: {c: e(f(i)) for c, i in at.items()} for k, f in (("d reading", lambda i: b["d reading"][:, i].mean(1)), ("d copy", lambda i: b["d copy"][:, i].mean(1)), ("r2 corr", lambda i: b["r2 corr"][:, i].mean(1)),
                                                                ("gap", lambda i: (b["d copy"][:, i] - b["d reading"][:, i]).mean(1)))}}
    above = [H.of_code(out, g, c)["gap"][1] > 0 for g in H.MAIN for c in H.DECIDE]
    return case, H.question1(out), [H.question2(out, c) for c in H.DECIDE], above


def worlds(tmp, seeds):
    import contextlib
    import io
    from multiprocessing import get_context

    with contextlib.redirect_stdout(io.StringIO()), get_context("fork").Pool(10) as pool:
        got = pool.map(world, [(c, s, tmp) for c in WANT for s in range(100, 100 + seeds)], chunksize=1)
    for case, (one, two) in WANT.items():
        g = [x for x in got if x[0] == case]
        count = lambda v: {k: v.count(k) for k in sorted(set(v))}  # noqa: E731
        print(f"{case} ({len(g)} worlds): question 1 {count([x[1] for x in g])}" + (f" (known: {one})" if one else "") + f"; question 2 {count([w for x in g for w in x[2]])}" + (f" (known: {two})" if two else "")
              + f"; the gap's interval above 0: {np.mean([x[3] for x in g]):.3f}")


def answer(case, result, count):
    import json

    d, (one, two) = json.loads(Path(result).read_text()), WANT[case]
    q1, q2 = H.question1(d), [H.question2(d, c) for c in H.DECIDE]
    need = [bool(v) for i, v in enumerate(H.checks(d).values()) if two or i != 3]  # check 4 is about question 2; the world without a known answer to it has a small difference
    ok = all(need) and one in (None, q1) and all(two in (None, q) for q in q2) and "CHECK 7 passes" in Path(count).read_text()
    print(f"WORLD {case}: {q1}; {q2}; checks {[bool(v) for v in H.checks(d).values()]}; {Path(count).read_text().splitlines()[-1]}: {'RIGHT' if ok else 'WRONG'}")


if __name__ == "__main__":
    {"pieces": lambda a: pieces(a[0]), "worlds": lambda a: worlds(a[0], int(a[2])), "answer": lambda a: answer(*a)}[sys.argv[1]](sys.argv[2:])
