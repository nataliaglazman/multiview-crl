"""Stage 327's mock run: the made-up people of test_score327.py laid out as the cluster's adni/ folder, with 32-voxel scans and
the small networks stage 319's own mock trained.
  python mock327.py lay ADNI RUNS319      python mock327.py answer ADNI      python mock327.py check ADNI
"""
import json
import shutil
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

import test_score327 as T

C, SIZE = T.C, 32
C.SEEDS, C.STEPS, STOPS = (42, 1), (10, 20), {"S": 20, "F": 10}
T.S319.SEEDS = C.SEEDS
PLACES = {"bank": "bank_n4_96", "far": "stage319/visits", "near": "stage327/near", "anchors.csv": "stage105/anchors.csv",
          "freesurfer.csv": "stage138/freesurfer.csv", "manifest.csv": "bank_n4_64/manifest.csv"}


def lay(adni, runs):
    raw = adni / "raw"
    raw.mkdir(parents=True)
    C.SEEDS, C.STEPS = (42, 1), (1000, 1250, 1500)  # what write() plants; its codes are not used here
    _, names, two, _ = T.write(raw, T.EVEN, size=SIZE)
    C.STEPS = (10, 20)
    g, bank = np.random.default_rng(3), raw / "bank"
    where = {str(s): (k, i) for k in C.SPLITS for i, s in enumerate(np.load(bank / f"{k}_ids.npy"))}
    for k, who in two.items():
        for view in ("t1", "flair"):
            scans = {s: np.load(bank / f"{s}_{view}.npy") for s in C.SPLITS}
            first = np.stack([scans[where[names[i]][0]][where[names[i]][1]] for i in who]).astype(np.float32)
            np.save(raw / k / f"visit1_{view}.npy", (first + 0.01 * g.standard_normal(first.shape)).astype(np.float16))
            np.save(raw / k / f"visit2_{view}.npy", (first + 0.3 * g.standard_normal(first.shape)).astype(np.float16))
        np.save(raw / k / "done.npy", np.ones((len(who), 2, 2), bool))
        np.save(raw / k / "alignment.npy", np.ones((len(who), 2)))
    for source, place in PLACES.items():
        (adni / place).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(raw / source, adni / place)
    shutil.rmtree(raw)
    (adni / "stage319" / "curves").mkdir()
    for arm in C.ARMS:
        for seed in C.SEEDS:
            name = C.NAME.format(arm=arm, seed=seed)
            shutil.copytree(runs / C.NAME.format(arm=arm, seed=42), adni / "runs" / name)
            report = json.loads((adni / "runs" / name / "report.json").read_text())
            report["args"] |= {"bank": str(adni / "bank_n4_96"), "seed": str(seed), "out": str(adni / "runs" / name)}
            (adni / "runs" / name / "report.json").write_text(json.dumps(report))
            (adni / "stage319" / "curves" / f"{arm}_s{seed}.json").write_text(json.dumps({"stop": STOPS[arm]}))


def answer(adni):
    """stage 319's own scorer on its own exports of these networks -> the score.json the gates compare with"""
    a = Namespace(codes=str(adni / "stage327/codes"), bank2=str(adni / "bank_n4_96"), far=str(adni / "stage319/visits"), near=str(adni / "stage327/near"),
                  anchors=str(adni / "stage105/anchors.csv"), freesurfer=str(adni / "stage138/freesurfer.csv"), manifest=str(adni / "bank_n4_64/manifest.csv"),
                  rates=str(T.HERE / "rates.csv"))
    T.S.set_up(a)
    paths = {f"{arm}_s{s}": str(adni / "stage319/exports" / f"{C.NAME.format(arm=arm, seed=s)}_step{STOPS[arm]:05d}.npz") for arm in C.ARMS for s in C.SEEDS}
    (adni / "stage319/score.json").write_text(json.dumps(T.stage_319s_answer(a, paths)))


def check(adni):
    g, z = json.loads((adni / "stage327/out/gates.json").read_text()), np.load(adni / "stage327/out/reads.npz")
    worst = max(abs(a - b) for k in ("2 anatomy M at the stops, here and in stage 319", "3 change slopes at the stops, here and in stage 319") for a, b in g[k].values())
    codes = g["1 codes: largest relative difference from stage 319's at the stops"]
    shape = (len(C.jobs()), len(T.S.QUANTITIES), T.S.DRAWS + 1)
    print(f"codes within {codes:.1e} of stage 319's export; anatomy and slopes within {worst:.1e} of its scorer; totals {z['reads'].shape}")
    return codes < 1e-3 and worst < 2e-3 and z["reads"].shape == shape and np.isfinite(z["reads"]).all()


if __name__ == "__main__":
    what, adni, *rest = sys.argv[1:]
    adni = Path(adni).resolve()
    if what == "lay":
        lay(adni, Path(rest[0]))
    elif what == "answer":
        answer(adni)
    else:
        sys.exit(0 if check(adni) else 1)
