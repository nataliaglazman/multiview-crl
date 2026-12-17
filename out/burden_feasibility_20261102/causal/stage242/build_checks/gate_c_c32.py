"""Build check (16 Dec, before submission): does stage 150's own calibrate_group, run here on stage 150's stored 2 mm
32-unit pooled readings, reproduce calibration_s150.json? If so, gate C can pass in this environment."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import read242 as R  # noqa: E402

rows = {}
for seed in R.SEEDS:
    key = R.label(32, seed)
    rows[seed] = {"pool": json.loads((R.STAGE150 / f"{key}.json").read_text())[key]}
codes = {R.label(32, s): {"pool": {"twonn": r["pool"]["twonn"], "noise_ratio": r["pool"]["noise_ratio"]}} for s, r in rows.items()}
ours = R.pooled_calibration(32, {s: codes[R.label(32, s)] for s in R.SEEDS}, 10)["estimated_dimensions"]
theirs = json.loads((R.STAGE150 / "calibration_s150.json").read_text())["2mm_c32"]["estimated_dimensions"]
diff = max(abs(ours[s] - theirs[s]) for s in R.SEEDS)
print(f"32 units: recomputed {ours}; stored {theirs}; max difference {diff:.2e}")
print("GATE C REPRODUCES AT 32 UNITS" if diff <= R.C_TOL else "GATE C DOES NOT REPRODUCE AT 32 UNITS")
