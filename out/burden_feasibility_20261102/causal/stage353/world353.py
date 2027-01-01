"""Made-up people for stage 353's trials: scans with an anatomy that measures follow, and tune353.py run as its jobs run it, with a made-up table of measures in place of ADNI's.
   python world353.py bank FOLDER        python world353.py driver TUNE353.py ARGS...
"""
import json
import runpy
import sys
from pathlib import Path

import numpy as np

N, USABLE, DRAW, INTO = {"train": 150, "val": 34, "test": 34}, 130, 64, {"val": 34, "test": 30}


def bank(out):
    out, r, k, number = Path(out), np.random.default_rng(353), 8, 0
    out.mkdir(parents=True)
    common, latent = r.standard_normal((1, 6, 6, 6), dtype=np.float32), {}
    for split, n in N.items():
        cells = 0.5 * r.standard_normal((n, 6, 6, 6), dtype=np.float32)
        x = (common + cells).repeat(k, 1).repeat(k, 2).repeat(k, 3)
        ids = [f"made{number + i:04d}" for i in range(n)]
        number += n
        for view, sign in (("t1", 1), ("flair", -1)):
            np.save(out / f"{split}_{view}.npy", (sign * x + 0.4 * r.standard_normal(x.shape, dtype=np.float32)).astype(np.float16))
        np.save(out / f"{split}_ids.npy", np.array(ids))
        latent.update({p: c.ravel()[:20].tolist() for p, c in zip(ids, cells)})
    (out / "bank_meta.json").write_text(json.dumps({"made": "world353.py"}))
    (out / "latent.json").write_text(json.dumps(latent))


def driver(script, *arguments):
    import both304 as B

    folder, measures = Path(arguments[arguments.index("--bank2") + 1]), json.loads((Path(B.__file__).parent / "measures.json").read_text())
    latent, names = json.loads((folder / "latent.json").read_text()), [x["name"] for x in measures["measures"]]
    mix = np.random.default_rng(1).standard_normal((20, len(names)))

    def table(name, ids, _a):
        everyone = np.concatenate(ids)
        rows = np.array([i for i, p in enumerate(everyone) if int(p[4:]) < USABLE or int(p[4:]) >= N["train"]])
        y = np.array([latent[p] for p in everyone[rows]]) @ mix
        return names, rows, y + 0.5 * np.array([np.random.default_rng(int(p[4:])).standard_normal(len(names)) for p in everyone[rows]]), None, 0

    B.table = table
    if arguments[0] in ("run", "people"):  # the wrapper added --bank2 FOLDER for this driver alone
        arguments = arguments[:-2]
    sys.argv = [script, *arguments]
    space = runpy.run_path(script)
    space["prep"].__globals__.update(DRAW=DRAW, INTO=INTO, WANT={"people": USABLE, "train": N["train"]}, HALF=0.95)
    {"prep": lambda *r: space["prep"](list(r)), "run": space["run"], "people": space["people"], "choose": lambda *r: space["choose"](list(r))}[arguments[0]](*arguments[1:])


if __name__ == "__main__":
    bank(sys.argv[2]) if sys.argv[1] == "bank" else driver(*sys.argv[2:])
