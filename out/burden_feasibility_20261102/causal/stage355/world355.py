"""Stage 355: made-up people and codes for the pilot's trial.
   python world355.py banks CHECKOUT_ADNI        after stage 353's world353.py made bank_n4_96: brain volumes, banks "with spots" (a cube that follows the amount), and a check that passed 16 and 32
   python world355.py codes CHECKOUT_ADNI good|weak      exports with known answers, at every saved step, for the scoring
"""
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")


def people(adni):
    import spots355

    n, volume, own, amount = spots355.people_of(adni)
    return {s: np.load(adni / f"bank_n4_96/{s}_ids.npy") for s in SPLITS}, n, volume, own, amount


def banks(adni):
    ids = [np.load(adni / f"bank_n4_96/{s}_ids.npy") for s in SPLITS]
    (adni / "bank_n4_192").mkdir()
    for s, i in zip(SPLITS, ids):
        np.save(adni / f"bank_n4_192/{s}_ids.npy", i)
    r = np.random.default_rng(0)
    with open(adni / "bank_n4_64/manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "mask_ml_t1"])
        w.writerows([i, 1000 + 100 * r.standard_normal()] for i in np.concatenate(ids))
    _, _, _, _, amount = people(adni)
    for name, size in (("16", 1), ("32", 2), ("16x4", 4), ("32x4", 8)):
        out, first = adni / f"stage355/bank_spots{name}", 0
        out.mkdir(parents=True)
        for s, i in zip(SPLITS, ids):
            shutil.copy(adni / f"bank_n4_96/{s}_ids.npy", out)
            for v, sign in (("t1", -1), ("flair", 1)):
                x = np.load(adni / f"bank_n4_96/{s}_{v}.npy")
                x[:, 20:26, 20:26, 20:26] += (sign * size * amount[first : first + len(i), None, None, None]).astype(x.dtype)
                np.save(out / f"{s}_{v}.npy", x)
            first += len(i)
        (out / "bank_meta.json").write_text("{}")
    reads = {f"{v}; {c}": {"r2": [0.0 if not c else 0.5 + c / 100, 0, 1]} for v in ("t1", "flair") for c in (0, 4, 8, 16, 32)}
    (adni / "stage355/read.json").write_text(json.dumps({"pass": [16, 32], "reads": reads}))


def codes(adni, world):
    ids, n, volume, own, _ = people(adni)
    sizes = np.cumsum([len(i) for i in ids.values()])[:-1]
    strength = {"good": {"con_32": 3, "ae_32": 0.35, "con_16": 2, "ae_16": 1.9}, "weak": {"con_32": 0.2, "ae_32": 0, "con_32x4": 3, "ae_32x4": 1}}[world]
    old = {f"stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s{s}_step20000": 0 for s in (42, 1, 2)}
    old.update({k.replace("333", "344").replace("aeenc", "aerecon"): 0 for k in old})
    files = {**{(f"stage355/exports/{t}_step{k:05d}", k): x * k / 20000 for t, x in strength.items() for k in range(0, 20001, 2000)}, **{(f, 20000): 0 for f in old}}
    for j, ((f, step), x) in enumerate(files.items()):
        r = np.random.default_rng(j)
        code = r.standard_normal((2, len(own), 512)) + r.standard_normal((1, 1, 512)) * volume[None, :, None]
        code[:, :, :40] += x * own[None, :, None] * r.choice([-1, 1], 40)
        (adni / f).parent.mkdir(parents=True, exist_ok=True)
        parts = np.split(code.astype(np.float32), sizes, axis=1)
        np.savez(adni / f"{f}.npz", meta=json.dumps({"step": step}), **{f"code_{s}": p for s, p in zip(SPLITS, parts)}, **{f"ids_{s}": i for s, i in ids.items()})
    (adni / "stage355/curves").mkdir(exist_ok=True)
    for t in strength:
        (adni / f"stage355/curves/{t}.json").write_text(json.dumps({"training_loss": {"first": 2.0, "last": 0.1}}))
    print(" ".join(strength))


if __name__ == "__main__":
    banks(Path(sys.argv[2])) if sys.argv[1] == "banks" else codes(Path(sys.argv[2]), sys.argv[3])
