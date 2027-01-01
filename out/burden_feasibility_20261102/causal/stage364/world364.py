"""Stage 364: made-up codes of the twelve runs, with known answers, for the scoring trial. The people are stage 355's made-up ones.   python world364.py CHECKOUT_ADNI lead|reverse"""
# The signal is weak on purpose: 174 people against 513 columns, and with a strong one (3.0, first trial) the second program's plain inverse is off by up to 1e-4.
import json
import sys
from pathlib import Path

import numpy as np

adni, world = Path(sys.argv[1]), sys.argv[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage355"))
import world355

ids, n, volume, own, _ = world355.people(adni)
cuts = np.cumsum([len(i) for i in ids.values()])[:-1]
size = {"con": 0.7, "ae": 0.0} if world == "lead" else {"con": 0.0, "ae": 0.7}
(adni / "stage364/exports").mkdir(parents=True, exist_ok=True)
(adni / "stage364/curves").mkdir(exist_ok=True)
for s in (1, 2, 3):
    for c in ("32", "32x4"):
        for k in ("con", "ae"):
            tag = f"{k}_{c}_s{s}"
            for step in range(0, 20001, 2000):
                r = np.random.default_rng([s, len(c), step, k == "con" and step > 0])
                code = r.standard_normal((2, len(own), 512)) + r.standard_normal((1, 1, 512)) * volume[None, :, None]
                code[:, :, :40] += size[k] * step / 20000 * own[None, :, None] * r.choice([-1, 1], 40)
                parts = np.split(code.astype(np.float32), cuts, axis=1)
                np.savez(adni / f"stage364/exports/{tag}_step{step:05d}.npz", meta=json.dumps({"step": step}), **{f"code_{x}": p for x, p in zip(ids, parts)}, **{f"ids_{x}": i for x, i in ids.items()})
            match = {"steps": list(range(0, 20001, 2000)), "top1": [0.8] * 11, "loss": [0.04] * 11} if k == "con" else None
            (adni / f"stage364/curves/{tag}.json").write_text(json.dumps({"tag": tag, "training_loss": {"first": 2.0, "last": 0.1}, "matching": match}))
            (adni / f"stage364/DONE_{tag}").write_text("made up\n")
