"""Stage 422 part A: how well T1 and FLAIR agree on 2 mm spots, on the current and the aligned 1 mm set. Stage 402's functions
(why/collect402.py), imported unchanged; CPU. Groups by the old offset are the same people on both sets.

    python agree422.py ADNI --out DIR
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import collect402 as K
import detail402

ap = argparse.ArgumentParser()
ap.add_argument("adni", type=Path)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
t0, out, people = time.time(), {}, None
with torch.no_grad():
    for name, bank in (("current", "bank_n4_192"), ("aligned", "bank_n4_192_aligned")):
        banks, n, ids = K.load(a.adni / bank)
        assert people is None or np.array_equal(people, ids), "other people or another order"
        people = ids
        p, own, (new,), _, _ = K.fit_and_read(banks, np.arange(n[0]), [np.arange(n[0], sum(n))], detail402.SCALES, detail402.BLOCK, "cpu")
        out[name] = dict(new_people=K.r_squared(new, p), training_people=K.r_squared(own, p),
                         thirds=K.aligned_thirds(banks, ids, a.adni / "stage402/why/offsets.csv", "cpu"))
        K.say(name, out[name])
        del banks, own, new
gap = {k: out[k]["thirds"]["best"][-1] - out[k]["thirds"]["worst"][-1] for k in out}
out.update(gap=gap, gap_mostly_gone=bool(gap["aligned"] < gap["current"] / 3), higher=bool(out["aligned"]["new_people"][-1] > out["current"]["new_people"][-1]),
           minutes=(time.time() - t0) / 60)
text = json.dumps(out, indent=1, allow_nan=False)
assert "_S_" not in text
a.out.mkdir(parents=True, exist_ok=True)
(a.out / "agree.json").write_text(text + "\n")
print(text, "\nAGREE422 DONE", flush=True)
