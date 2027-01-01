"""Stage 382: made-up codes, measures and saved parts for the trial of its CPU jobs. The people are stage 353's and 355's made-up ones (218, of whom 194 with measures). No real data.
   python world382.py make ADNI better|worse|none      the three models' codes at every step, stage 371's code and its saved parts, stage 364's saved reads
   python world382.py driver SCRIPT ARGS               SCRIPT as the job runs it, with the made-up table of measures and twenty studies a measure
better: swapped runs keep the amount and the measures best; worse: least; none: they are the plain runs with other noise."""
import json
import multiprocessing
import runpy
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

import bias304 as F
import both304 as B
import core281 as C

F.K, USABLE, N_TRAIN, LAT = 20, 130, 150, 12
names = [x["name"] for x in json.loads((Path(__file__).resolve().parents[1] / "stage371/measures371.json").read_text())["measures"]]
latent = lambda n: np.random.default_rng(9).standard_normal((n, LAT))


def table(name, ids, _a):
    n = sum(map(len, ids))
    rows = np.array([i for i in range(n) if i < USABLE or i >= N_TRAIN][: USABLE + 64])
    y = latent(n) @ np.random.default_rng(8).standard_normal((LAT, len(names))) / LAT**0.5 + 0.3 * np.random.default_rng(7).standard_normal((n, len(names)))
    return names, rows, y[rows], None, C.BOOT_SEED_FS


def make(adni, world):
    import all371 as X
    import score305 as S
    import spots355

    adni = Path(adni)
    ids = {s: np.load(adni / f"bank_n4_96/{s}_ids.npy").astype(str) for s in ("train", "val", "test")}
    n, volume, own, _ = spots355.people_of(adni)
    cuts, z = np.cumsum([len(i) for i in ids.values()])[:-1], latent(len(own))
    # (weight of the amount, noise on the measures)
    size = {"con": (.35, 1.0), "ae": (0.0, 1.6), "swap": {"better": (.9, .5), "worse": (0.0, 2.0), "none": (.35, 1.0)}[world], "Se": (0.0, 1.0)}

    def code(kind, s, step):
        r = np.random.default_rng([s, step, list(size).index(kind)])
        w, noise = size[kind]
        x = np.stack([np.tanh(z @ np.random.default_rng([s, v]).standard_normal((LAT, 512)) * .3) + noise * r.standard_normal((len(own), 512)) + r.standard_normal(512) * volume[:, None] * .3 for v in range(2)])
        x[:, :, :40] += w * step / 20000 * own[None, :, None] * r.choice([-1, 1], 40)
        return x

    def save(path, x, step):
        path.parent.mkdir(parents=True, exist_ok=True)
        S.save(path.parent, path.stem, dict(zip(ids, np.split(x.astype(np.float32), cuts, axis=1))), ids, {"step": step})

    for s in (1, 2, 3):
        for k in ("con", "ae", "swap"):
            for step in range(0, 20001, 2000):
                save(adni / f"stage{382 if k == 'swap' else 364}/exports/{k}_32_s{s}_step{step:05d}.npz", code(k, s, step), step)
    for s, (f, _) in enumerate(X.FILES["Se"]):
        save(adni / f, code("Se", s + 4, 20000), 20000)
    (adni / "stage371/parts").mkdir(parents=True)
    X.B.table = table
    todo = [Namespace(out=str(adni / f"stage371/parts/bias_Se_side_{i}.npz"), test="bias", kind="Se", how="side", chunk=str(i), folds=None, adni=str(adni)) for i in range(18)]
    with multiprocessing.get_context("fork").Pool(8) as pool:
        pool.map(X.score_cmd, todo, chunksize=1)
    steps = list(range(0, 20001, 2000))
    match = {"steps": steps, "top1": [.8] * 11, "loss": [.04] * 11}
    for d in ("curves", "match"):
        (adni / "stage382" / d).mkdir(exist_ok=True)
    for s in (1, 2, 3):
        t = f"swap_32_s{s}"
        (adni / f"stage382/curves/{t}.json").write_text(json.dumps({"tag": t, "training_loss": {"first": 2.0, "last": .3}, "places": "made up", "matching": match, "partner matching": match}))
        import hashlib
        (adni / f"stage382/curves/{t}.sha.json").write_text(json.dumps({"sha256": hashlib.sha256((adni / f"stage382/exports/{t}_step20000.npz").read_bytes()).hexdigest()}))
        (adni / f"stage382/match/{t}.json").write_text(json.dumps({"share": {k: {"8": .5, "12": .5, "16": .5, "24": .5, "all": .5} for k in ("swap", "plain")}}))


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(*sys.argv[2:])
    else:
        B.table = table
        sys.argv = sys.argv[2:]
        runpy.run_path(sys.argv[0], run_name="__main__")
