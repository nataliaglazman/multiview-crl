"""Stage 353: what mock353.sh's folder must hold after its runs.   python check_mock353.py STAGE_OUT ADNI WORK RUN_B   (from the made-up checkout, by mock353.sh)"""
import json, os, shutil, subprocess, sys
import numpy as np, torch
o, a, w, run = sys.argv[1:]
sys.path.insert(0, f"{o}/../../stage353")
import tune353 as T
bad = []
x, y = (torch.load(f, map_location="cpu", weights_only=False) for f in (f"{a}/runs/{run}/model_00100.pt", f"{w}/unbroken_j1p5_/model_00100.pt"))
far = max(float((x[p][k].double() - y[p][k].double()).abs().max()) for p in ("model", "pool") for k in x[p] if x[p][k].numel())
print(f"B, stopped and continued, against an unbroken run: largest difference in any weight {far:.1e}")
if far > 1e-6: bad.append("B, stopped and continued, differs from an unbroken run")  # one wrong batch or optimiser state moves weights by about the learning rate, 1e-4
T.INTO = {"val": 34, "test": 30}
ids = {s: T.ids_of(f"{a}/bank_n4_96", s) for s in ("train", "val", "test")}
tune = {s: T.ids_of(f"{o}/s353_tune", s) for s in ("train", "val", "test")}
if [len(tune[s]) for s in tune] != [86, 34, 30] or set(np.concatenate(list(tune.values()))) != set(ids["train"]): bad.append("the tuning scans' people")
for s in tune:
    for v in ("t1", "flair"):
        big, small = np.load(f"{a}/bank_n4_96/train_{v}.npy"), np.load(f"{o}/s353_tune/{s}_{v}.npy")
        if not all(np.array_equal(small[i], big[ids["train"].tolist().index(p)]) for i, p in enumerate(tune[s])): bad.append(f"scan and person part ways: {s} {v}")
f = f"{o}/exports/tune_B_100.npz"
T.people(f, "tune", f"{o}/s353_tune")
d = dict(np.load(f)); d["ids_train"] = d["ids_train"].copy(); d["ids_train"][0] = d["ids_val"][0]
np.savez(f"{w}/leak.npz", **d)
shutil.copytree(f"{o}/s353_tune", f"{w}/leakbank"); np.save(f"{w}/leakbank/train_ids.npy", d["ids_train"])
for where, turn in ((f"{w}/leakbank", "tune"), (f"{o}/s353_tune", "tune")):
    try: T.people(f"{w}/leak.npz", turn, where); bad.append("a leak was not seen")
    except SystemExit as e: print("refused:", e)
c = json.load(open(f"{o}/choice.json"))
print("scores", c["scans"], "people", c["people"])
# the choice pairs each code with its own person: codes made of what the measures are made of read them, the same codes given to other people do not
latent = json.load(open(f"{a}/bank_n4_96/latent.json"))
for x, turn in (("A", 0), ("B", 1), ("C", 7)):
    e = dict(np.load(f"{o}/exports/tune_{x}_100.npz"))
    for s in ("train", "val", "test"):
        z = np.array([latent[p] for p in np.roll(e[f"ids_{s}"], turn)], np.float32)
        e[f"code_{s}"] = np.stack([np.tile(z, 26)[:, :512]] * 2)
    np.savez(f"{w}/known_{x}.npz", **e)
job = open(f"{o}/../../stage353/job_cpu353.sh").read()
env = dict(os.environ, PYTHONPATH=next(l for l in job.splitlines() if l.startswith("export PYTHONPATH=")).split("=", 1)[1].replace("$H", f"{o}/../../stage353").replace("$A", a).replace("$D", f"{o}/../.."))
flags = [y for f in ("adni", "anchors", "freesurfer", "manifest", "demographics", "apoe", "plasma", "mmse", "tables146", "tables173", "ashs") for y in (f"--{f}", "none")]
got = subprocess.run(["python", f"{o}/../../stage353/tune353.py", "choose", f"{w}/known.json", "--curves", f"{o}/curves", "--exports", *(f"{w}/known_{x}.npz" for x in "ABC"),
                      "--measures", f"{o}/../../stage304/quick/measures.json", *flags, "--bank2", f"{a}/bank_n4_96"], env=env, capture_output=True, text=True)
print(got.stdout, got.stderr[-800:])
k = json.load(open(f"{w}/known.json")) if got.returncode == 0 else None
if not k or k["choice"] != "A" or k["score"]["A"] < 0.5 or max(k["score"]["B"], k["score"]["C"]) > 0.1: bad.append("the choice does not pair codes and people")
print("MOCK 353", "FAILS " + str(bad) if bad else "PASSES")
