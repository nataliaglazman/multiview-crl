"""Stage 465: the words of both programs at and around the lines, and one inside set and one code at the real size read by both programs (own and exchanged people). No real data.   python test_score465.py"""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import score425 as S
import score431 as M
import score465 as C

tree = ast.parse(Path(__file__).with_name("recount465.py").read_text())
R = {"np": np, "S": S, "lowest": [np.inf]}
exec(compile(ast.Module([x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name in ("first", "second", "errors", "finite", "apart", "guess", "centred")], []), "recount465.py", "exec"), R)
up, down = (.01, .02, .015), (-.01, -.02, -.015)
A, HOLDS = "THE AUTOENCODER IS AHEAD: ", f"HOLDS: {C.MORE}"
CASES = [((.015, .001, .03), up, "LEAD", HOLDS), ((.0149, .001, .03), up, "SMALL LEAD", "NOT SHOWN"), ((.02, .001, .03), (.03, .03, -.001), "CAN'T TELL", "NOT SHOWN"), ((.02, 0, .03), up, "CAN'T TELL", "NOT SHOWN"),
         ((.005, -.001, .015), up, "LEVEL", "NOT SHOWN"), ((.005, -.001, .0151), up, "CAN'T TELL", "NOT SHOWN"), ((0, -.015, .015), (.01, -.01, 0), "LEVEL", "NOT SHOWN"), ((-.005, -.0151, .001), down, "CAN'T TELL", "NOT SHOWN"),
         ((-.015, -.03, -.001), down, A + "LEAD", "NOT SHOWN"), ((-.0149, -.03, -.001), down, A + "SMALL LEAD", "NOT SHOWN"), ((-.02, -.03, -.001), (-.03, -.03, .001), "CAN'T TELL", "NOT SHOWN"), ((.05, .04, .06), (.05, .05, 0), "CAN'T TELL", "NOT SHOWN")]
for v, c, one, two in CASES:
    assert C.word(v, c) == R["first"](v, c) == one and C.word2(v, c) == R["second"](v, c) == two, (v, c, C.word(v, c), C.word2(v, c))
print(f"PASS 1: the words, both programs, {len(CASES)} cases")

r, n = np.random.default_rng(0), 1354
study = np.repeat(np.arange(4), (708, 351, 230, 65))
p = SimpleNamespace(study=study, where=np.eye(4)[study])
R["study"], R["groups"] = study, [np.flatnonzero(study == s) for s in range(4)]
h = r.normal(size=(n, 12))
y = h @ r.normal(size=(12, 30)) / np.sqrt(12) + .6 * r.normal(size=(n, 30)) + r.normal(size=(4, 30))[study]
x = np.stack([h @ r.normal(size=(12, 8192)) + 6 * r.standard_t(2, size=(n, 8192)) + 5 * r.normal(size=(4, 8192))[study] for _ in range(2)])
at = r.choice(8192, 800, replace=False)
x[:, :, at] *= .01
for v in (0, 1):
    x[v, r.integers(0, n, 800), at] += 200 * r.random(800)
code = np.stack([h @ r.normal(size=(12, 512)) + 3 * r.normal(size=(n, 512)) + 5 * r.normal(size=(4, 512))[study] for _ in range(2)])
order, fold = np.arange(n), np.zeros(n, int)
for k in range(4):
    i = np.flatnonzero(study == k)
    order[i], fold[r.permutation(i)] = r.permutation(i), np.arange(len(i)) % 5
p.folds = [(np.flatnonzero(fold), np.flatnonzero(fold == 0))]
for name, z in (("inside, own people", x), ("inside, exchanged people", x[:, order]), ("code, own people", code), ("code, exchanged people", code[:, order])):
    ((fit, out, kern),) = M.kernels(p, z)
    t = S.without(p.where, y, fit)
    t, gram, got = t / t[fit].std(0), 0, {}
    for q in z:
        q = R["centred"](q, fit)
        if z.shape[2] == 8192:
            q = np.clip(q / q[fit].std(0), -20, 20)
            q = q - q[fit].mean(0)
            q = R["centred"](np.clip(q / q[fit].std(0), -20, 20), fit)
        else:
            q = R["centred"](q / q[fit].std(0), fit)
        gram = gram + q @ q.T * 512 / q.shape[1]
    for way, theirs in (("left out", "left out"), ("kept apart", "apart")):
        kern.way = way
        pred = M.two_steps(kern, t[fit], M.WIDE)[0]
        again = R["guess"](gram, 1024, fit, out, t[fit], np.array(M.WIDE), (theirs,))[theirs]
        got[way] = 1 - ((t[out] - pred) ** 2).sum() / (t[out] ** 2).sum()
        off = np.abs(pred - again).max(0)  # where two tiny penalties tie to the last digits, the programs may pick different ones; that must be rare and change next to nothing
        far = np.abs(((t[out] - pred) ** 2).sum(0) - ((t[out] - again) ** 2).sum(0)).max() / len(out)
        assert far < 5e-4 and (off > 1e-4).sum() <= 1, (name, way, far, off.max())
    assert kern.low > 0 and kern.left < 1e-9 and abs(got["left out"] - got["kept apart"]) < .015 and (got["left out"] > .3 if "own" in name else -.05 < min(got.values()) and max(got.values()) < .01), (name, got, kern.low)
    print(f"PASS 2: {name}: left out {got['left out']:+.3f}, kept apart {got['kept apart']:+.3f}, smallest denominator {kern.low:.1e}; the second program within {far:.0e}")
bad = x.copy()
bad[0, 3, 7] = np.nan
try:
    ((fit, out, kern),) = M.kernels(p, bad)
    M.two_steps(kern, t[fit], M.WIDE)
    raise AssertionError("a NaN went through")
except (RuntimeError, np.linalg.LinAlgError, ValueError) as e:
    print("PASS 3: a NaN stops the reading:", str(e)[:60])
print("ALL TESTS PASS")
