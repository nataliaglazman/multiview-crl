"""Stage 345: the scoring path (read, rule, recount) on made-up codes of made-up people, in four worlds with a known answer, and every gate. No real data.

  python trial345.py FOLDER            the trial
  python trial345.py FOLDER job        only the first world, whole (11 saved steps) and laid out for job_score345.sh: FOLDER/helps/adni
"""
import contextlib
import csv
import io
import json
import shutil
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import norm

import score345 as Q
import spot340 as S
import spots343

root = Path(sys.argv[1])
JOB = sys.argv[2:] == ["job"]
Q.STEPS = Q.STEPS if JOB else 4000  # three saved steps instead of eleven
STEPS = list(range(0, Q.STEPS + 1, Q.EVERY))
COUNTS = {"train": 360, "val": 90, "test": 50}
LOUD, FAINT = 2.6, 0.4  # how strongly a code's one direction shows the amount: read about .75, and about .05


def world(name, strength):
    """strength(detail, kind, number of the run) -> (T1, FLAIR) at the last two steps; the untrained network shows nothing."""
    adni = root / name / "adni"
    for x in ("bank_n4_192", "bank_n4_64", "stage330/exports", "stage330/curves", "stage345/exports", "stage345/curves", "stage345/parts"):
        (adni / x).mkdir(parents=True)
    rng, first, ids = np.random.default_rng(1), 0, {}
    for s, n in COUNTS.items():
        ids[s] = np.array([f"made-up-{first + i:04d}" for i in range(n)], dtype=object)
        np.save(adni / f"bank_n4_192/{s}_ids.npy", ids[s])
        first += n
    with open(adni / "bank_n4_64/manifest.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["subject", "mask_ml_t1"])
        w.writerows([i, 1500 + 120 * rng.standard_normal()] for s in ids for i in ids[s])
    S.SEED = spots343.SEED
    _, volume, _, value = S.people_of(adni)
    amount = norm.cdf(value)
    amount = (amount - amount.mean()) / amount.std()

    def export(path, step, shown):
        code = rng.standard_normal((2, first, 32)) + 0.7 * volume[:, None] * rng.standard_normal(32)
        for v in range(2):
            w = rng.standard_normal(32)
            code[v] += shown[v] * amount[:, None] * w / np.linalg.norm(w)
        at = np.cumsum(list(COUNTS.values()))[:-1]
        parts = dict(zip(COUNTS, np.split(code.astype(np.float32), at, axis=1)))
        np.savez(path, **{f"code_{s}": x for s, x in parts.items()}, **{f"ids_{s}": x.astype(str) for s, x in ids.items()}, meta=json.dumps({"step": step, "units": 32}))

    for part, (d, k, s) in Q.RUNS.items():
        i = Q.SEEDS.index(s)
        stop = STEPS[1 + i % 2]
        curve = [{"step": t, "heldout_loss": 3.0 if t == 0 else 0.1 if t == stop else 0.2} for t in STEPS]
        (adni / f"stage345/curves/{part}.json").write_text(json.dumps({"arm": Q.ARMS[d], "kind": k, "seed": int(s), "stop": stop, "curve": curve, "training_loss": {"first": 1.0, "last": 0.1}}))
        for t in STEPS:
            export(adni / f"stage345/exports/{Q.run_name(d, k, s)}_step{t:05d}.npz", t, strength(d, k, i) if t else (0, 0))
    for part, (arm, s) in Q.CONTROLS.items():
        (adni / f"stage330/curves/{arm}_g02_s{s}.json").write_text(json.dumps({"stop": 12000}))
        export(adni / f"stage330/exports/adni_n4_192_{arm}_g02_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s{s}_step12000.npz", 12000, (0, 0))
    labelled = {"t1; sharp": 0.61, "t1; blurred": 0.36, "flair; sharp": 0.86, "flair; blurred": 0.79}
    (root / name / "reads.json").write_text(json.dumps({"reads": {f"{k}; 4": {"r2": [v, v - 0.1, v + 0.1]} for k, v in labelled.items()}}))
    (root / name / "plant.json").write_text(json.dumps({"reader": labelled}))
    return adni


def one(job):
    adni, part = job
    with contextlib.redirect_stdout(io.StringIO()):
        Q.read(adni / f"stage345/parts/{part}.npz", part, adni)


def rule(name, out="result.json"):
    text, adni = io.StringIO(), root / name / "adni"
    with contextlib.redirect_stdout(text):
        Q.rule(root / name / out, adni, adni / "stage345/parts", root / name / "reads.json", root / name / "plant.json")
    return json.loads((root / name / out).read_text()), text.getvalue()


def recount(name, out="result.json"):
    return subprocess.run([sys.executable, str(Path(__file__).with_name("recount345.py")), str(root / name / out), "--adni", str(root / name / "adni"), "--procs", "4"], capture_output=True, text=True)


HELPS, WITHOUT, LOST, OPEN = "1 MM DETAIL HELPS THE MODEL KEEP THE FACTOR", "KEPT WITHOUT 1 MM DETAIL", "LOST EITHER WAY", "NOT SETTLED"
WORLDS = {
    "helps": (lambda d, k, i: (LOUD, LOUD) if (d, k) == ("sharp", "alike") else (0, LOUD) if k == "alike" else (0, 0), "alike", HELPS, (5, 0)),
    "without": (lambda d, k, i: (LOUD, LOUD) if k == "random" else (FAINT, LOUD), "random", WITHOUT, (5, 5)),
    "lost": (lambda d, k, i: (0, LOUD) if k == "alike" else (0, FAINT), "alike", LOST, (0, 0)),
    "open": (lambda d, k, i: (LOUD, LOUD) if (d, k) == ("sharp", "random") and i < 3 else (0, 0), "random", OPEN, (3, 0)),
}

if __name__ == "__main__":
    root.mkdir(parents=True, exist_ok=False)
    if JOB:
        adni = world("helps", WORLDS["helps"][0])
        for x in ("plant", *Q.RUNS):
            (adni / f"stage345/DONE_{x}").touch()
        (adni / "stage343").mkdir()
        (root / "helps/reads.json").rename(adni / "stage343/read.json")
        (root / "helps/plant.json").rename(adni / "stage345/plant.json")
        raise SystemExit(print("WORLD WRITTEN"))
    for name, (strength, chosen, words, kept) in WORLDS.items():
        adni = world(name, strength)
        with Pool(4) as pool:
            pool.map(one, [(adni, part) for part in [*Q.RUNS, *Q.CONTROLS]], chunksize=1)
        d, text = rule(name)
        a = d["answer"][d["chosen"]]
        assert not d["gates"] and d["chosen"] == chosen and a["verdict"] == words and (a["kept"]["sharp"], a["kept"]["blurred"]) == kept, (name, d["gates"], d["chosen"], a)
        again = recount(name)
        assert again.returncode == 0 and "RECOUNT AGREES" in again.stdout, again.stdout + again.stderr[-2000:]
        print(f"world '{name}': {words}, gap {a['gap'][0]:+.2f} [{a['gap'][1]:+.2f}, {a['gap'][2]:+.2f}]; {again.stdout.splitlines()[0]}", flush=True)
        if name == "helps":
            print(text)
    # the second program notices a changed read and a changed word
    d = json.loads((root / "helps/result.json").read_text())
    d["reads"]["blurred_alike_s1"]["t1"][STEPS.index(d["stop"]["blurred_alike_s1"])] += 1e-4
    (root / "helps/bad.json").write_text(json.dumps(d))
    assert recount("helps", "bad.json").returncode == 1
    # every gate stops the reading
    adni = root / "helps/adni"

    def spoil(path, change):
        keep = path.read_bytes()
        change(path)
        d, text = rule("helps", "bad.json")
        path.write_bytes(keep)
        assert d["gates"] and "NOTHING IS READ" in text and "VERDICT" not in text, path
        return d["gates"]

    def edit(**new):
        def change(path):
            x = json.loads(path.read_text())
            x.update(new)
            path.write_text(json.dumps(x))
        return change

    print(spoil(root / "helps/plant.json", edit(reader={"t1; sharp": 0.61, "t1; blurred": 0.36, "flair; sharp": 0.80, "flair; blurred": 0.79})))
    print(spoil(adni / "stage345/curves/sharp_random_s3.json", edit(training_loss={"first": 1.0, "last": 0.6})))
    good, seen = adni / "stage345/parts/sharp_alike_s42.npz", adni / "stage345/parts"
    part = dict(np.load(good))
    print(spoil(seen / "nospot_sharp_s1.npz", lambda p: np.savez(p, **{**part, "steps": [12000], "r": part["r"][1:2]})))
    print(spoil(good, lambda p: np.savez(p, **{**part, "r": part["r"][[1, 1, 2]]})))
    # the borders of the words
    for n, m, gap, words in ((4, 1, [0.10, 0.01, 0.2], HELPS), (4, 1, [0.099, 0.01, 0.2], OPEN), (4, 1, [0.10, 0.0, 0.2], OPEN), (4, 2, [0.3, 0.2, 0.4], OPEN), (3, 1, [0.3, 0.2, 0.4], OPEN),
                             (4, 4, [0.3, 0.2, 0.4], WITHOUT), (1, 1, [0.3, 0.2, 0.4], LOST), (0, 4, [-0.3, -0.4, -0.2], OPEN)):
        assert Q.verdict(n, m, gap) == words, (n, m, gap)
    shutil.rmtree(root)
    print("TRIAL DONE")
