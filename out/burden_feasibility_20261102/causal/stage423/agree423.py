"""Stage 423: how well T1 and FLAIR agree on 2 mm spots (one voxel), on the current and the aligned 2 mm set. Stage 402's functions
(why/collect402.py), imported unchanged; CPU.

    python agree423.py ADNI --out DIR
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import collect402 as K

ap = argparse.ArgumentParser()
ap.add_argument("adni", type=Path)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
t0, out, people = time.time(), {}, None
with torch.no_grad():
    for name, bank in (("current", "bank_n4_96"), ("aligned", "bank_n4_96_aligned")):
        banks, n, ids = K.load(a.adni / bank)
        assert people is None or np.array_equal(people, ids), "other people or another order"
        people = ids
        p, own, (new,), _, _ = K.fit_and_read(banks, np.arange(n[0]), [np.arange(n[0], sum(n))], (1,), 3, "cpu")
        out[name] = dict(new_people=K.r_squared(new, p), training_people=K.r_squared(own, p))
        K.say(name, out[name])
        del banks, own, new
out.update(times=out["aligned"]["new_people"][-1] / out["current"]["new_people"][-1], minutes=(time.time() - t0) / 60)
text = json.dumps(out, indent=1, allow_nan=False)
assert "_S_" not in text
a.out.mkdir(parents=True, exist_ok=True)
(a.out / "agree.json").write_text(text + "\n")
print(text, "\nAGREE423 DONE", flush=True)
