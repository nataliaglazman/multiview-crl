"""Stage 383's program on made-up people where the answer is known. No real data.   python test383.py [JOBS]"""
import sys

import numpy as np

import hippo383 as Q


def world(kind, seed, n=982, units=300):
    r = np.random.default_rng([seed, 5])
    general, local, own = r.standard_normal((3, n))
    h = .55 * general + .5 * local + .67 * own
    near = np.column_stack([.6 * general + .7 * local + .4 * r.standard_normal(n) for _ in range(12)])
    far = np.column_stack([.7 * general + .7 * r.standard_normal(n) for _ in range(12)])
    gen = np.column_stack([.9 * general + .4 * r.standard_normal(n) for _ in range(7)])
    t = np.column_stack([h, h + .3 * r.standard_normal(n), h + .3 * r.standard_normal(n)])
    more = {"neighbours": local, "own": own, "general": general, "none": 0 * own, "itself": h}[kind]
    codes = {}
    for side, name in enumerate(("R1", "P1t")):
        for s in Q.SEEDS:
            q = np.random.default_rng([seed, side, int(s)])
            f = np.column_stack([general + .8 * q.standard_normal(n), (local if kind != "neighbours" else 0) + 1.5 * q.standard_normal(n), .0 * own + q.standard_normal(n),
                                 (more if side == 0 else 0) + (.7 if kind in ("own", "itself") else .5) * q.standard_normal(n), *q.standard_normal((20, n))])
            codes[name, s] = f @ q.standard_normal((f.shape[1], units)) + .5 * q.standard_normal((n, units))
    return codes, t, {"Near": near, "Far": far, "General": gen}, np.arange(n) >= 710


if __name__ == "__main__":
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    for kind in ("neighbours", "general", "own", "itself", "none"):
        for seed in (1, 2):
            d = Q.analyse(*world(kind, seed), None, jobs, widths={"512": Q.PAIR["512"]})
            b, c = d["widths"]["512; straight; sum"], d["checks"]
            f = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
            print(f"WORLD {kind} {seed}: lead {f(b['lead'])}; left Near {f(b['after']['Near']['left'])}, yardstick {f(b['after']['Near']['yardstick'])}, Far {f(b['after']['Far']['left'])}, General {f(b['after']['General']['left'])}; own {f(b['own lead'])}; "
                  f"blurred prediction {c['what the set predicts, blurred']['512; straight; Near']}; shuffled {c['shuffled']['largest']:.3f}: {Q.verdict(b)}", flush=True)
