"""Stage 502: the two programs against each other on made-up numbers.   python test_again502.py formula | words"""
import json
import sys

import numpy as np

import free502 as F


def formula():
    import recount502 as R

    P, rng, good = F.pairs476(), np.random.default_rng(11), []
    for case, (n, maps, noise) in enumerate(((300, 1, 3), (260, 13, 5))):
        s = rng.normal(size=(n + 40, 25)) * np.linspace(1, .3, 25)
        raw = [(s @ rng.normal(size=(25, 520)) + noise * rng.normal(size=(n + 40, 520))) * rng.uniform(.2, 4, 520) for _ in range(2)]
        f = F.fit([P.places(F.equal(x.astype(np.float32), n, maps), n) for x in raw], n)
        g = R.formula([x.astype(np.float32) for x in raw], n, maps, jobs=4)
        far = [abs(float(f["alpha"]) - g[3]), abs(f["chance"] - g[2])]
        for cut in F.CUTS:
            for t in F.TS:
                a, b = F.said(f, t, cut), R.told(g, t, cut)
                far.append(float(np.abs(a - np.stack(b)).max()) if a.shape[2] == b[0].shape[1] else np.inf)
        good.append(max(far) < 1e-4)
        print("ok  " if good[-1] else "FAIL", f"case {case}: {len(f['s'])} patterns, held back {float(f['alpha']):.3g}, above chance {int((f['s'] > f['chance']).sum())}; largest distances", " ".join(f"{x:.1e}" for x in far), flush=True)
    return good


def words():
    """Made-up results of every kind: do both programs say the same? Six outcomes."""
    import answer502 as A
    import recount502 as R

    O, good, seen = F.O, [], set()
    for sub in ("parts", "parts1", "parts2"):
        (O / sub).mkdir(parents=True, exist_ok=True)
    names = ("a", "b", "c", "d", "e", "f", "g", "spot")
    for case, (v, s, g, keep, some) in enumerate(((.0, .0, .0, 10, 1), (-.02, -.003, -.09, 0, 0), (-.045, -.02, -.02, 9, 1), (-.008, .01, -.06, 4, 0), (-.003, -.03, .02, 10, 0), (-.01, .0, -.03, 9, 1))):
        rng = np.random.default_rng(case)
        base, people = {"c": .266, "P": .306, "S": .306 + s, "V": .306 + v}, rng.normal(0, .012, 1001)
        for q, d in F.tasks():
            read, f1 = base.get(q[0], .3), {"c": .58, "V": .62 + g}.get(q[0], .62)
            wob = lambda sd, k: np.r_[0, rng.normal(0, sd, k)]
            np.savez(O / f"parts/{q}_{d}_side.npz", measures=read + rng.normal(0, .001) + people + wob(.004, 1000), score=f1 + rng.normal(0, .01) + wob(.012, 400), agreement=np.full(1001, {"a": .605, "b": .514}.get(q[1:], .3)), found=np.full((401, 7), .5), whole=np.zeros((1, 7)))
        for q in F.REAL:
            F.write(O / f"parts1/code_{q}.json", {h: {"t": 1., "numbers": 300, "agreement": .6} for h in "0abfk"})
            F.write(O / f"parts1/fit_{q}.json", {"above chance": 200, "note": {"held back": 1., "longer grid": False, "shared": 100., "chance": [.05]}})
        for d in range(F.DRAWS):
            F.write(O / f"parts2/vectors_{d}.json", {"note": ""} | {f"V {c} {t}": {"numbers": 37, "strong": [.99] * 2, "weak": [[.9] * 6 + [.5 if d < keep else .1]] * 2, "own": [.05] * 2} for c in F.CUTS for t in F.TS})
        for q, n in F.SETS.items():
            for d in range(n):
                own = [.8] * 6 + [.6 if d < keep else .2] * 2
                F.write(O / f"parts2/scenes_{q}_{d}.json", {f"{k} {c} {t}": {"numbers": 200, "own parts": [own, own], "contrast, brightness": [[.1, .1]] * 2} for k in "VP" for c in F.CUTS for t in F.TS})
            F.write(O / f"parts2/networks_{q}.json", [[[.5] * 10] * 2] * 10)
        F.write(O / "parts2/simulated.json", {f"{k} {c} {t}": {"numbers": 300, "T1": dict.fromkeys(names, .5 if some else .1), "FLAIR": dict.fromkeys(names, .7)} for k in ("V1", "P1", "P2", "P3") for c in F.CUTS for t in F.TS})
        n = A.Numbers()
        a = A.answer(n, A.part2())
        z = {}
        for q, d in F.tasks():
            with np.load(O / f"parts/{q}_{d}_side.npz") as x:
                z.setdefault(q, []).append({k: x[k] for k in ("score", "measures")})
        b = R.words(lambda q, k: np.stack([x[k] for x in z[q]]), R.kept_again())
        good.append(a["words"] == b)
        seen |= {f"{k}: {x}" for k, x in b.items() if k in "1234"}
        print("ok  " if good[-1] else "FAIL", f"outcome {case}:", b if good[-1] else [(k, a["words"].get(k), b.get(k)) for k in {*a["words"], *b} if a["words"].get(k) != b.get(k)], flush=True)
        lines = A.table(a)
    print("     words met:", sorted(seen), "; lines in the table:", len(lines))
    return good


if __name__ == "__main__":
    g = {"formula": formula, "words": words}[sys.argv[1]]()
    print(f"{sum(map(bool, g))} of {len(g)} pass")
    sys.exit(not all(g))
