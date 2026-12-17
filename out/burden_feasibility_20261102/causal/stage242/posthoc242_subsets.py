"""Stage 242, described after the reading (16 Dec about 22:00): does the held-out calibration's view noise behave like
ADNI's held-out view disagreement? Synthetic only.

Rule H came out incomplete: at 128-1,024 units ADNI's held-out codes read lower than a 7-latent code under the held-out
protocol at their own noise ratio. Two plain checks of the calibration's noise model (stage 108's generator: each view
gets its own even, independent noise, scaled to the noise ratio):
  1. how far the held-out reading rises with the noise ratio (ADNI: training subsets read about 30 at ratio .04,
     held-out subjects about 15 at ratio .2-.24);
  2. how the held-out reading moves when the held-out set is halved or quartered (ADNI's rises at every 2 mm width).
Same generator, conditions and protocol as read242.held_calibration (standardize on the first 1,016 subjects, read m
on the last 396), at 512 units, D 7, 10 and 16, noise ratios 0, .04 and .234 (ADNI's held-out median at 512 units),
two draws, halves and quarters averaged over 8 random draws as score242 does.
    python posthoc242_subsets.py > posthoc242_subsets.log
"""

import json
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CAUSAL = HERE.parent
sys.path.insert(0, str(CAUSAL / "stage113"))
import calibration as C113  # noqa: E402

T = C113.T
UNITS, DIMS, RATIOS, DRAWS, REPEATS = 512, (7, 10, 16), (0.0, 0.04, 0.234), 2, 8


def subset_mean(m, size, rng):
    return statistics.fmean(T.WE.twonn(m[rng.choice(len(m), size, replace=False)]) for _ in range(REPEATS))


def main():
    conditions = list(dict.fromkeys((law, sigma) for law, sigma, _ in C113.bank_like()))
    print(f"generator held-out readings at {UNITS} units: TwoNN on 396 / mean over {REPEATS} halves (198) / quarters (99)")
    print("condition       D  ratio | full   half   quarter | half - full")
    for ci, (law, sigma) in enumerate(conditions):
        for di, d in enumerate(DIMS):
            for ri, ratio in enumerate(RATIOS):
                full, half, quarter = [], [], []
                for draw in range(DRAWS):
                    rng = np.random.default_rng([242, 3, UNITS, ci, di, ri, draw])
                    x = T.codes(T.N, [T.SD] * d, UNITS, law, sigma, ratio, rng)
                    _, read = T.WE.standardize(x[:, : T.N_FIT], x[:, T.N_FIT :])
                    m = (read[0] + read[1]) / 2
                    full.append(T.WE.twonn(m))
                    half.append(subset_mean(m, 198, rng))
                    quarter.append(subset_mean(m, 99, rng))
                f, h, q = (statistics.fmean(v) for v in (full, half, quarter))
                print(f"{law + '|' + str(sigma):<15s} {d:>2d}  {ratio:.3f} | {f:5.2f}  {h:5.2f}  {q:5.2f} | {h - f:+.2f}")
    codes = json.loads((HERE / "run" / "score.json").read_text())["codes"]
    print("\nADNI held-out readings (run/score.json): full / half / quarter | half - full")
    for res, widths in (("2mm", (32, 64, 128, 512, 1024)), ("3mm", (16, 32, 64, 128, 256, 512))):
        for u in widths:
            for s in ("42", "1", "2"):
                h = codes[f"{res}_c{u}_s{s}"]["held"]
                print(f"{res}_c{u}_s{s:<3s} | {h['twonn']:5.2f}  {h['twonn_0.5']:5.2f}  {h['twonn_0.25']:5.2f} | "
                      f"{h['twonn_0.5'] - h['twonn']:+.2f}")


if __name__ == "__main__":
    main()
