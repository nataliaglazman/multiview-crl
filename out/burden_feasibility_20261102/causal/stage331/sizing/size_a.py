import numpy as np, time
from size331 import *
if __name__ == "__main__":
    t = time.time()
    codes = ["con|a", "con|b", "ae|a", "reg|a", "con1|a", "ae1|a"]
    got = run(codes, 40, S=100, K=60)
    print("time", round(time.time() - t))
    arms = list(got[0])
    f = lambda a, g: np.array([w[a][g][0] for w in got])
    print("reads R2 (held out):")
    for c in codes: print(f"  {c:8s}", np.round(np.mean([w[f'{c}|{s}']['r2'] for w in got for s in range(3)], 0), 2))
    print(f"{'arm':10s} {'brain-table':>12s} {'known':>7s} {'table':>7s} | links found of 2, false of 33")
    for c in codes + ["true", "useless"]:
        names = [f"{c}|{s}" for s in range(3)] if c in codes else [c]
        v = {g: np.mean([f(a, g) for a in names]) for g in ("brain-table", "known", "table", "brain-table tp", "brain-table fp")}
        print(f"{c:10s} {v['brain-table']:12.3f} {v['known']:7.3f} {v['table']:7.3f} | {v['brain-table tp']:.2f} {v['brain-table fp']:.2f}")
    print("\npairs: true gap, SD over worlds of the gap, subset SD x2 (mean), rate of 'better' (gap>=.05, lower end>0, all nine pairs)")
    for g in ("brain-table", "known"):
        for a, b in (("con|a", "con|b"), ("con|a", "ae|a"), ("reg|a", "con|a"), ("con1|a", "ae1|a"), ("reg|a", "ae|a")):
            A = np.array([[w[f"{a}|{s}"][g] for s in range(3)] for w in got]); B = np.array([[w[f"{b}|{s}"][g] for s in range(3)] for w in got])  # worlds, seeds, 1+K
            d = A.mean(1) - B.mean(1); sd = 2 * d[:, 1:].std(1)
            nine = (A[:, :, None, 0] - B[:, None, :, 0]).min((1, 2)) > 0
            low = d[:, 0] - 1.96 * sd
            rates = {line: float(np.mean((d[:, 0] >= line) & (low > 0) & nine)) for line in (.03, .05, .08)}
            print(f"  {g:12s} {a:7s} - {b:7s} gap {d[:, 0].mean():+.3f}  SD {d[:, 0].std():.3f}  subsets {sd.mean():.3f}  lower end>0 {np.mean(low > 0):.2f}  nine {nine.mean():.2f}  better at {rates}")
