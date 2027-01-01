"""Stage 477: made-up codes for the reading job's trial, with known answers: A back from FLAIR only, B nothing, C back from both, D from FLAIR; networks trained without spots nothing. The people are stage 355's made-up ones.   python world477.py CHECKOUT_ADNI
The signal is kept weak: few people against 513 numbers, where the second program's plain inverse is less exact (stage 364)."""
import json
import sys
from pathlib import Path

import numpy as np

adni = Path(sys.argv[1])
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage355"))
import read477 as R
import world355

ids, n, volume, own, _ = world355.people(adni)
cuts = np.cumsum([len(i) for i in ids.values()])[:-1]
O = adni / "stage477"
for d in ("exports", "curves", "parts"):
    (O / d).mkdir(parents=True, exist_ok=True)
SIZE = {"A": (0, .9), "B": (0, 0), "C": (.9, .9), "D": (0, .9), "N": (0, 0), "U": (0, 0)}
for i, tag in enumerate(["A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3", "D1", *R.CLEAN, *R.USUAL]):
    for step, file in R.files_of(adni, tag).items():
        file.parent.mkdir(parents=True, exist_ok=True)
        r = np.random.default_rng([477, i, step])
        code = r.standard_normal((2, len(own), 512)) + r.standard_normal((1, 1, 512)) * volume[None, :, None]
        for v in (0, 1):
            code[v, :, :60] += SIZE[tag[0]][v] * step / 20000 * own[:, None] * r.choice([-1, 1], 60)
        np.savez(file, meta=json.dumps({"step": step}), **{f"code_{x}": p for x, p in zip(ids, np.split(code.astype(np.float32), cuts, axis=1))}, **{f"ids_{x}": k for x, k in ids.items()})
    if tag[0] in "ABCD":
        row = lambda s: {"step": s, "heldout_loss": .1, "among 32": .9, "matched": .8, "matched, training people": 1.0, "small": {"validation": {"right": .5}, "training": {"right": .6}} if tag[0] == "B" else None}
        c = {"arm": tag[0], "seed": int(tag[1]), "curve": [row(0), row(20000)], "partner": [row(0), row(20000)], "losses, step 50 and last": [[2, 1], [.1, .5]]}
        if tag[0] != "B":
            c |= {R.TASK[0]: [[.9, .9], [.6, .6]], R.TASK[1]: {"20000": [.7, .7]}}
        (O / f"curves/{tag}.json").write_text(json.dumps(c))
        (O / f"DONE_{tag}").write_text("1\n")
(O / "asked.json").write_text(json.dumps({"reads": {"A as they are": [.02, .68], "C as they are": [.47, .83], "A no spots": [0, 0]}}))
print("WORLD DONE")
