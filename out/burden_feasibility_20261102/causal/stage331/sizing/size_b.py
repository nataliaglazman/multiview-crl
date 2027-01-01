import sys, time
import numpy as np
from size331 import *
def table(got, pairs, factor, title):
    print(title)
    for a, b in pairs:
        A = np.array([[w[f"{a}|{s}"]["brain-table"] for s in range(3)] for w in got]); B = np.array([[w[f"{b}|{s}"]["brain-table"] for s in range(3)] for w in got])
        d = A.mean(1) - B.mean(1); sd = factor * d[:, 1:].std(1)
        nine = (A[:, :, None, 0] - B[:, None, :, 0]).min((1, 2)) > 0
        low, true = d[:, 0] - 1.96 * sd, d[:, 0].mean()
        cover = np.mean(np.abs(d[:, 0] - true) <= 1.96 * sd)
        print(f"  {a:6s} - {b:6s} gap {true:+.3f}  SD over worlds {d[:, 0].std():.3f}  interval SD {sd.mean():.3f}  covers {cover:.2f}  shift in subsets {np.mean(d[:, 1:].mean(1) - d[:, 0]):+.3f}  better at .05: {np.mean((d[:, 0] >= .05) & (low > 0) & nine):.2f}", flush=True)
if __name__ == "__main__":
    S, K, part, worlds = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
    t = time.time()
    got = run(["con|a", "con|b", "ae|a", "reg|a"], worlds, S=S, K=K, part=part, procs=3)
    table(got, (("con|a", "con|b"), ("con|a", "ae|a"), ("reg|a", "con|a")), np.sqrt(part / (1 - part)), f"studies {S}, subsets {K} of {part}, worlds {worlds}, {time.time() - t:.0f} s")
