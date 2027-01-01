"""How often would stage 321's words be wrong with five seeds a cell? The seed-to-seed spread of each factor's reading is
that of the paper's ten 10-unit codes (stage 162's labels.json: stage 97's seeds 66-75, kernel readout of the own parts).
Each made-up study draws five S codes and five F codes whose true readings are given, and applies the rules."""
import json
from pathlib import Path
import numpy as np
S = Path(__file__).resolve().parents[2]; NAMES = ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"]
codes = json.loads((S / "stage162" / "labels.json").read_text())["codes"]
R = np.array([[codes[f"c10_s{s}"][v]["own_r2"] for v in ("T1", "FLAIR")] for s in range(66, 76)]).min(1)  # lower of the two scans
mean, sd = R.mean(0), R.std(0, ddof=1); rng = np.random.default_rng(321); N = 200000
print("the paper's ten codes, lower of the two scans: " + ", ".join(f"{n} {m:.2f} (sd {s:.3f})" for n, m, s in zip(NAMES, mean, sd)))
def words(true_s, true_f, spread_s, spread_f):
    s, f = true_s + spread_s * rng.standard_normal((N, 5)), true_f + spread_f * rng.standard_normal((N, 5)); held = (f >= .40).sum(1)
    kept = (held >= 4) & (f.mean(1) >= s.mean(1) - .10); gone = held <= 1; return kept.mean(), 1 - kept.mean() - gone.mean(), gone.mean()
print("\nfactor      true reading S -> F     kept   fading  dropped   (F's spread: the same as S's, and .10 where the factor is fading)")
for j, falls in ((5, (0, .05, .10, .15, .20, .40, .52, .75)), (6, (0, .05, .10, .15, .20, .40, .52, .70)), (2, (0, .05, .10, .15, .20))):
    for fall in falls:
        a = words(mean[j], mean[j] - fall, sd[j], sd[j]); b = words(mean[j], mean[j] - fall, sd[j], .10)
        print(f"{NAMES[j]:10s}  {mean[j]:.2f} -> {mean[j] - fall:5.2f}          " + "  ".join(f"{100 * q:5.1f}%" for q in a) + "      " + "  ".join(f"{100 * q:5.1f}%" for q in b))
ok = np.ones(N, bool)
for j in range(5):
    s, f = (mean[j] + sd[j] * rng.standard_normal((N, 5)) for _ in range(2)); ok &= ((f >= .40).sum(1) >= 4) & (f.mean(1) >= s.mean(1) - .10)
print(f"\nall five lasting factors read 'kept' when nothing is lost: {100 * ok.mean():.2f}% of studies")
