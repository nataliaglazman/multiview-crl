"""Made-up ADNI for stage 328's test and rehearsal: world318's 430 made-up people and their tables, thirteen kinds of code in the files that a made-up codes328.json names,
the reads that stages 313 and 315 saved, and stage 323's parts of the two 2 mm codes. Eight measures, six of them in the bias test, ten studies, two folds. No real data.

  python world328.py make FOLDER better|same        FOLDER/adni, FOLDER/codes328.json, FOLDER/sets328.json, FOLDER/measures.json
"""
import json
import multiprocessing
import sys
from pathlib import Path

import numpy as np

import both304 as B
import ways323 as M
import world318 as X

UNITS = {512: 48, 256: 32, 128: 24, 64: 16}  # made-up widths in place of the real ones
KINDS = {"R1": 512, "P1": 512, "P1t": 512, "R256": 256, "P256": 256, "P256t": 256, "R128": 128, "P128": 128, "P128t": 128, "R64": 64, "P64": 64, "P64t": 64, "Rstop": 512}
RUNS, FIRST = (42, 1, 2), ("R1", "P1", "P1t", "R256", "R128", "R64", "Rstop")
ORDER = X.BEST
N_TRAIN = X.N["train"]


def code(kind, run, world):
    """Contrastive codes hold all six factors. In the world "better" the autoencoders lack the lesion's second factor and are noisier, less so at the partner's step."""
    seed, units = 1000 * list(KINDS).index(kind) + run, UNITS[KINDS[kind]]
    poor = world == "better" and kind[0] == "P"
    return X.code(seed, (1.6 if kind.endswith("t") else 1.8) if poor else 1.0, units, hides=(3,) if poor else ())


def rep(x):
    return ("code", x.shape[2], None, x[:, :N_TRAIN], x[:, N_TRAIN:])


def averaged(x):
    z = [(v - v[:N_TRAIN].mean(0)) / (v[:N_TRAIN].std(0) + 1e-12) for v in x]
    return np.stack([(z[0] + z[1]) / 2] * 2)


def reads(job):
    folder, kind, how, table, world = job
    names, rows, y, cov, seed = X.table(table, None, None)
    x = {f"{kind}_s{s}": rep(averaged(code(kind, s, world)) if how == "average" else code(kind, s, world)) for s in RUNS}
    r2, boot, held = B.read(x, rows, N_TRAIN, y, cov, seed, {"average": "T1"}.get(how, how), list(x))
    if folder:
        np.savez(Path(folder) / f"read_{kind}_{how}.npz", names=np.array(names, dtype=str), r2=r2, boot=boot, held=held)
    return kind, how, r2


def part323(job):
    """One of stage 323's parts for a 2 mm code: R (the made-up Rstop) or E."""
    folder, c, how, i, world = job
    names, rows, y, _, seed = X.table("whole", None, None)
    want = ORDER[i::6]
    x = [code("Rstop", s, world) if c == "R" else X.code(7000 + s, .5, UNITS[512]) for s in RUNS]
    got = [M.estimate(B.block(rep(v), how)[rows], y[:, [names.index(m) for m in want]], want, rows >= N_TRAIN, seed) for v in x]
    np.savez(Path(folder) / f"best_{how}_{c}_0_{i}of6.npz", names=want, labels=[str(s) for s in RUNS], ways=M.WAYS, held=1, price=got[0][0], **{k: np.array([g[j] for g in got]) for j, k in ((1, "unread"), (2, "bias"), (3, "spread"))})


def make(root, world, workers=4):
    root, adni = Path(root), Path(root) / "adni"
    files = {}
    for kind, width in KINDS.items():
        for s in RUNS:
            home = "stage313" if kind in FIRST else "stage315"
            f = adni / home / "exports" / f"{kind}_s{s}.npz"
            f.parent.mkdir(parents=True, exist_ok=True)
            x = code(kind, s, world)
            np.savez(f, code_train=x[:, :250], code_val=x[:, 250:350], code_test=x[:, 350:], **{f"ids_{k}": v for k, v in X.IDS.items()}, meta=json.dumps({"step": 100 + s}))
            files.setdefault(kind, {})[str(s)] = {"file": str(f.relative_to(adni)), "step": 100 + s, "units": UNITS[width]}
    for folder in ("stage313/score/parts", "stage315/score/parts", "stage323/parts", "stage323c/parts"):
        (adni / folder).mkdir(parents=True, exist_ok=True)
    jobs = [(adni / ("stage313" if k in FIRST else "stage315") / "score/parts", k, h, "whole", world) for k in KINDS if k != "Rstop" for h in ("T1", "FLAIR", "both", "average")]
    more = [(adni / ("stage323" if h == "both" else "stage323c") / "parts", c, h, i, world) for c in "RE" for h in ("T1", "FLAIR", "both") for i in range(6)]
    with X.tables(), multiprocessing.get_context("fork").Pool(workers) as pool:
        pool.map(reads, jobs, chunksize=1)
        pool.map(part323, more, chunksize=1)
        own = pool.map(reads, [("", "R1", h, "own", world) for h in ("T1", "FLAIR", "both", "average")])
    faint = [X.NAMES.index(x) for x in X.NAMES[:3]]
    sets = {"average": X.NAMES, "faint third": X.NAMES[:3], "middle third": X.NAMES[3:6], "strong third": X.NAMES[6:],
            "types": {"White-matter lesions": [B.LESION], "Ventricles and fluid": ["ST96SV"], "Cortex volume": [x for x in X.NAMES if x not in (B.LESION, "ST96SV")]},
            "stage 314, R1's particular parts, faint third": {{"both": "side"}.get(h, h): float(np.median(r2, 0)[faint].mean()) for _, h, r2 in own}}
    import hashlib

    for v in (v for k in files.values() for v in k.values()):
        v["sha"] = hashlib.sha256((adni / v["file"]).read_bytes()).hexdigest()[:12]
    (root / "codes328.json").write_text(json.dumps(files, indent=1))
    (root / "sets328.json").write_text(json.dumps(sets, indent=1))
    (root / "measures.json").write_text(json.dumps({"measures": [{"name": x} for x in ORDER]}))
    return adni


if __name__ == "__main__":
    print("MADE", make(sys.argv[2], sys.argv[3]))
