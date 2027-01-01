"""Stage 341: may the test start? The pilot's rule, a working autoencoder, and under 24 hours of training (an upper guess: time grows with the number of runs)."""
import json
import sys

import numpy as np

import run341 as R

p = json.loads((R.HERE / "out/pilot.json").read_text())
t = p["seconds"]
hours = 7 * (10 / 3 * (t["pilot_match_full"] + t["pilot_rebuild_full"]) + 3 * t["pilot_labels_full"]) / 3600
loss = np.load(R.RUNS / "pilot_rebuild_full/run.npz")["losses"]
fell = float((loss[:, -10:].mean(1) / loss[:, 0]).max())
ok = p["passes"] and hours < 24 and fell <= .60
print(f"pilot passes: {p['passes']}; the test takes at most about {hours:.1f} hours; the autoencoder's loss fell to {fell:.3f} of its start: {'START' if ok else 'STOP'}", flush=True)
sys.exit(not ok)
