"""Stage 249's gates and checks (rules in causal/stage249/NOTES.md).

  python test_noise249.py                    # fast: the flows, gate G1 on the arrays, the shared directions, gate G2
  python test_noise249.py --g1-full [--workers 3] [--out gates.json]
                                             # gate G1 in full: N0's draws 0-2 scored as stage 240's n0.json holds them

Run with run_noise249.sh's PYTHONPATH.
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path

import numpy as np

import core240 as C
import memorisation as MEM
import noise240 as N
import noise249 as R
import seed_stability as S

HERE = Path(__file__).resolve().parent
STAGE240 = HERE.parent / "stage240"
N0_STORED = STAGE240 / "sim" / "n0.json"
G1_TOL = 1e-12  # correction 1: the scores' floating-point round-off (largest seen 1.0e-15)


def test_flow_inverts():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((500, 14)) * 1.7
    for gamma in (0.25, 1.0, 2.5, 5.0):
        fwd, inv = R.make_flow(np.random.default_rng(7), 14, gamma)
        y = fwd(x)
        assert np.max(np.abs(y - x)) > 1e-3, "the flow did nothing"
        assert np.max(np.abs(inv(y) - x)) < 1e-10, gamma
        assert np.max(np.abs(fwd(inv(x)) - x)) < 1e-10, gamma
    fwd, inv = R.make_flow(np.random.default_rng(7), 14, 0.0)
    assert fwd(x) is x and inv(x) is x


def test_flow_same_parameters_every_gamma():
    """Common random numbers: the flows' parameters do not depend on gamma, so the stream after them is the same."""
    a, b = np.random.default_rng(3), np.random.default_rng(3)
    R.make_flow(a, 14, 0.0)
    R.make_flow(b, 14, 2.0)
    assert a.random() == b.random()


def same_arrays(one, two):
    (c1, x1, i1), (c2, x2, i2) = one, two
    for s in N.SEEDS:
        for part in range(2):
            assert np.array_equal(c1[s][part], c2[s][part])
    assert np.array_equal(x1, x2) and np.array_equal(i1, i2)


def test_g1_arrays():
    """Gate G1 on the arrays: with gamma = 0 and per-seed directions, N0 (q = 0) and N1 (q = 6) draws equal
    noise240.generate's exactly."""
    for q, draws in ((0, (0, 1, 2)), (6, (0, 1))):
        prm = R.DEFAULTS | {"q": q, "shared": 0.0, "gamma": 0.0}
        for i in draws:
            old = N.generate(np.random.default_rng([N.BASE_SEED, i, q]), dict(N.DEFAULTS) | {"q": q})
            new = R.generate(*R.streams(i, q), prm)
            same_arrays(old, new)


def test_n0r_keeps_n0_subjects_measures_image():
    """The main stream runs as N0's: N0R's measures and image equal N0's draw for draw, at any gamma."""
    for i, gamma in ((0, 1.0), (3, 2.5)):
        _, x0, i0 = N.generate(np.random.default_rng([N.BASE_SEED, i, 0]), dict(N.DEFAULTS))
        _, x1, i1 = R.generate(*R.streams(i, 0), R.DEFAULTS | {"gamma": gamma})
        assert np.array_equal(x0, x1) and np.array_equal(i0, i1)


def test_shared_directions():
    prm = R.DEFAULTS | {"gamma": 1.0}
    rng, rng2 = R.streams(0, 0)
    _, keep = R.codes_part(rng, rng2, prm)
    first = keep["carried"][0]
    assert all(np.array_equal(first, keep["carried"][s]) for s in N.SEEDS)
    assert list(first[:N.D_LEAD]) == list(range(N.D_LEAD))
    assert all(N.D_LEAD + N.D_FINE <= j < N.D_LEAD + N.D_FINE + N.D_OTHER for j in first[N.D_LEAD:])
    # per seed (N1R): each seed's 6 further directions are finer ones, drawn as N1 draws them
    rng, rng2 = R.streams(0, 6)
    _, keep = R.codes_part(rng, rng2, R.DEFAULTS | {"q": 6, "shared": 0.0, "gamma": 1.0})
    assert all(all(N.D_LEAD <= j < N.D_LEAD + N.D_FINE for j in keep["carried"][s][N.D_LEAD:]) for s in N.SEEDS)


def test_one_content():
    """With no curve, fingerprint or noise, N0R's seeds at gamma = 0 are linear maps of one content (each seed's code
    is an exact linear function of another's); with gamma > 0 they are not, though the flows are one-to-one."""
    base = R.DEFAULTS | {"curve": 0.0, "fp": 0.0, "noise": 0.0, "view_noise": 0.0}
    for gamma, linear in ((0.0, True), (2.0, False)):
        codes, _, _ = R.generate(*R.streams(0, 0), base | {"gamma": gamma})
        a, b = codes[0][0][0], codes[1][0][0]
        a1 = np.hstack([a, np.ones((len(a), 1))])
        resid = b - a1 @ np.linalg.lstsq(a1, b, rcond=None)[0]
        share = (resid ** 2).sum() / ((b - b.mean(0)) ** 2).sum()
        assert (share < 1e-20) if linear else (share > 1e-3), (gamma, share)


def test_kappa_scales_noise_only():
    rng, rng2 = R.streams(0, 0)
    codes, keep = R.codes_part(rng, rng2, R.DEFAULTS | {"gamma": 1.0})
    state = rng.bit_generator.state
    x1, i1 = R.measures_part(rng, R.DEFAULTS | {"kappa": 1.0}, keep)
    rng.bit_generator.state = state
    x2, i2 = R.measures_part(rng, R.DEFAULTS | {"kappa": 0.5}, keep)
    assert np.array_equal(i1, i2)
    assert np.var(x2) < np.var(x1)
    rng.bit_generator.state = state
    x3, _ = R.measures_part(rng, R.DEFAULTS | {"kappa": 1.0}, keep)
    assert np.array_equal(x1, x3)


def test_targets_and_distance():
    means = {"a_new": 0.66, "cross_seed": 0.87, "own_train": 0.80, "own_new": 0.20}
    assert R.meets("a_new", 0.688) and not R.meets("a_new", 0.689)
    assert not R.meets("own_train", 0.80) and R.meets("own_new", 0.20)
    d = R.distance(means, R.CODE_TARGETS)
    assert abs(d - ((0.002 / 0.03) ** 2 + (0.05 / 0.03) ** 2)) < 1e-12
    cells = [{"setting": {"gamma": 1.0}, "D": 2.0}, {"setting": {"gamma": 1.5}, "D": 9.0},
             {"setting": {"gamma": 1.5}, "D": 1.0}]
    assert [c["D"] for c in R.ranked(cells)] == [1.0, 9.0, 2.0]


def git_unchanged(path):
    root = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, cwd=path.parent,
                          check=True).stdout.strip()
    rel = path.resolve().relative_to(root)
    head = subprocess.run(["git", "rev-parse", f"HEAD:{rel}"], capture_output=True, text=True, cwd=root)
    now = subprocess.run(["git", "hash-object", str(path)], capture_output=True, text=True, cwd=root, check=True)
    return head.returncode == 0 and head.stdout.strip() == now.stdout.strip()


def g2():
    """Gate G2: stage 240's four modules come from causal/stage240/, as committed; their hashes."""
    out = {}
    for mod in (C, MEM, S, N):
        path = Path(mod.__file__).resolve()
        out[mod.__name__] = {"file": str(path.relative_to(HERE.parents[3])),
                             "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                             "from stage240": path.parent == STAGE240.resolve(), "as committed": git_unchanged(path)}
    out["pass"] = all(v["from stage240"] and v["as committed"] for v in out.values())
    return out


def test_g2():
    assert g2()["pass"]


def full_draw(i):
    return R.draw((i, "N0", R.DEFAULTS | R.SCENARIOS["N0"], "full", (1.0,)))


def diff(a, b, path=""):
    """Largest absolute difference between two JSON trees of numbers; a structural mismatch is infinite."""
    if isinstance(a, dict):
        if set(a) != set(b):
            return float("inf"), path
        best = (0.0, path)
        for k in a:
            best = max(best, diff(a[k], b[k], f"{path}/{k}"), key=lambda t: t[0])
        return best
    if isinstance(a, list):
        if len(a) != len(b):
            return float("inf"), path
        best = (0.0, path)
        for k, (x, y) in enumerate(zip(a, b)):
            best = max(best, diff(x, y, f"{path}[{k}]"), key=lambda t: t[0])
        return best
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)), path
    return (0.0 if a == b else float("inf")), path


def g1_full(workers):
    stored = {r["draw"]: r for r in json.loads(N0_STORED.read_text())["draws"]}
    with mp.get_context("fork").Pool(workers) as pool:
        mine = pool.map(full_draw, (0, 1, 2))
    out = {}
    for r in mine:
        old = stored[r["draw"]]
        gaps = {k: diff(old[k], r[k]) for k in ("realism", "anatomy")}
        out[f"draw {r['draw']}"] = {k: {"max |diff|": v[0], "where": v[1]} for k, v in gaps.items()}
        out[f"draw {r['draw']}"]["seconds"] = r["seconds"]
    gaps = [v[k]["max |diff|"] for d, v in out.items() if d.startswith("draw") for k in ("realism", "anatomy")]
    out["exact"] = all(g == 0.0 for g in gaps)
    out["pass"] = all(g <= G1_TOL for g in gaps)  # correction 1 (NOTES.md): round-off allowed, arrays stay bitwise
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--g1-full", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out", default=str(HERE / "gates.json"))
    a = p.parse_args()
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}", flush=True)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}", flush=True)
    gates = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {}
    gates["G2"] = g2()
    gates["fast tests"] = {"run": len(tests), "failed": failed}
    if a.g1_full:
        gates["G1 full"] = g1_full(a.workers)
        print(json.dumps(gates["G1 full"], indent=1), flush=True)
    Path(a.out).write_text(json.dumps(gates, indent=1))
    print(f"{len(tests) - failed}/{len(tests)} fast tests pass; G2 {'passes' if gates['G2']['pass'] else 'FAILS'}"
          + (f"; G1 full {'passes' if gates['G1 full']['pass'] else 'FAILS'}" if a.g1_full else ""), flush=True)
    return 1 if failed or not gates["G2"]["pass"] or (a.g1_full and not gates["G1 full"]["pass"]) else 0


if __name__ == "__main__":
    sys.exit(main())
