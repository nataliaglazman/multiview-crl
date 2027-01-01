"""End-to-end test on made-up codes in files laid out like the real ones: rotated true factors + noise; Y has lost burden. No saved code is opened.  python test374.py [reads]"""
import json, sys
from pathlib import Path
import numpy as np
import patch374 as P, sets374 as S, score374 as Q, judge374 as J
T = Path("mock")


def fake(name):
    s = lambda r: (r, T / f"{r}.npz")
    return dict(bank=S.MAIN, names=S.NAMES, x=[s(f"c10_s{i}") for i in range(6)], y=[s(f"ae10_s{i}") for i in range(3)], lost={v: {f"ae10_s{i}": ["burden"] for i in range(3)} for v in S.SOURCES})


def write():
    from fast374 import read
    r, spec = np.random.default_rng(1), fake("A"); zc = Q.factors(S.MAIN, spec); z = (zc - zc.mean(0)) / zc.std(0); low = z.copy(); low[:, 2] = read(np.delete(z, 2, 1), z[:, [2]])[:, 0]
    for base, runs in ((z, spec["x"]), (low, spec["y"])):
        for _, p in runs:
            e = [base @ np.linalg.qr(r.standard_normal((7, 7)))[0] + .36 * r.standard_normal(z.shape) for _ in range(2)]
            np.savez(p, emb_view1=e[0], emb_view2=e[1], z_content=zc, meta=json.dumps(dict(content_factor_names=S.NAMES, step=20000, untrained=False, factor_digest="x", generator_digest="y")))


if __name__ == "__main__":
    S.spec = fake
    if "reads" in sys.argv:
        write(); Q.main("A", 1000, T / "A_1000.npz", 6)
    r = J.one_set("A", 1000, T, "d3", dict(np.load("areas_main.npz")))
    for v in S.SOURCES:
        print(v, {k: r[v][k] for k in ("visible", "area", "shuffled", "mean")})
        for l in "12":
            print("  level", l, {k: q for k, q in r[v][l].items() if q is not None and k not in ("counted", "gap")})
    # the verdict's words, by hand
    ok = dict(found=.9, placed=.9, false=0., bent=0., bent_reversed=0., reversed=0.)
    mk = lambda **c: {s: {v: {"area": .1, "1": {**ok, **c.get(s + "1", {})}, "2": {**ok, **c.get(s + "2", {})}} for v in S.SOURCES} for s in ("A", "C1", "C2")}
    want = [({}, "passes", "passes", "less can be read, and missing"), ({"A2": {"found": .5}}, "passes", "dropped", "less can be read only"), ({"A1": {"found": .5}}, "dropped", "passes", "dropped"), ({"C21": {"found": .7}}, "limited", "passes", "less can be read, and missing"), ({"C12": {"bent": .2}}, "passes", "dropped", "less can be read only"), ({"C11": {"bent": 1.}}, "passes", "passes", "less can be read, and missing"), ({"C11": {"false": .2}}, "dropped", "passes", "dropped"), ({"A1": {"placed": None}}, "limited", "passes", "less can be read, and missing")]
    for c, a, b, o in want:
        q = J.verdict(mk(**c)); assert (q["level 1"]["word"], q["level 2"]["word"], q["outcome"]) == (a, b, o), (c, q)
    print("verdict words: all", len(want), "as they should be")
