"""Stage 404: what mock404.sh's folder must hold after its runs.   python check_mock404.py STAGE_OUT ADNI WORK RUN_D FINAL_ARM   (from the made-up checkout, by mock404.sh)"""
import json, os, shutil, subprocess, sys
import numpy as np, torch
o, a, w, run, arm = sys.argv[1:]
H = f"{o}/../../stage404"
sys.path[:0] = [H, f"{o}/../../stage353"]
import tune353 as T, tune404 as U
bad = []
x, y = (torch.load(f, map_location="cpu", weights_only=False) for f in (f"{o}/runs/{run}/model_00100.pt", f"{w}/unbroken_j1p5_/model_00100.pt"))
far = max(float((x[p][k].double() - y[p][k].double()).abs().max()) for p in ("model", "pool") for k in x[p] if x[p][k].numel())
print(f"D, stopped and continued, against an unbroken run: largest difference in any weight {far:.1e}")
if far > 1e-6: bad.append("D, stopped and continued, differs from an unbroken run")  # one wrong batch or optimiser state moves weights by about the learning rate, 1e-4
names = {k: json.load(open(f"{o}/runs/{open(f'{o}/DONE_tune_{k}').read().strip()}/report.json"))["args"] for k in "ABCD"}
print("settings that differ between the tuning runs:", {k: sorted({str(names[x].get(k)) for x in names}) for k in names["A"] if k != "out" and len({str(names[x].get(k)) for x in names}) > 1})
# the real gate G2 on each tuning run (the jobs ran it with the made-up numbers of people only), and what it must refuse
S = "adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s42"
def rep(k, as_arm=None, turn="tune", report=None):
    r = open(f"{o}/DONE_{'tune_' + k if turn == 'tune' else 'final_s42'}").read().strip()
    try: U.run(report or f"{o}/runs/{r}/report.json", f"{o}/logs/{r}.log", f"{a}/runs/{S}/report.json", turn, as_arm or k, "42", "100", "50", f"{w}/x.json"); return "accepted"
    except SystemExit as e: return f"refused: {str(e)[:230]}"
for k in "ABCD":
    said = rep(k); print(f"gate G2 as written, run {k}: {said}")
    if said != "accepted" and "does not halve" not in said: bad.append(f"G2 on {k}")
for k, other in (("B", "A"), ("A", "C"), ("D", "A"), ("C", "D")):
    said = rep(k, other); print(f"run {k} given as set-up {other}: {said}")
    if said == "accepted": bad.append(f"run {k} passed as {other}")
r = open(f"{o}/DONE_tune_A").read().strip(); t = open(f"{o}/runs/{r}/report.json").read()
for old, new, what in (('"jitter": "1.5"', '"jitter": "3.0"', "other shifts"), ('"recon_only": "False"', '"recon_only": "True"', "an autoencoder")):
    assert old in t, old
    open(f"{w}/changed.json", "w").write(t.replace(old, new, 1)); said = rep("A", report=f"{w}/changed.json"); print(f"run A with {what}: {said}")
    if said == "accepted": bad.append(what)
# a final run that does not start as S does
r = open(f"{o}/DONE_final_s42").read().strip(); d = json.load(open(f"{o}/runs/{r}/report.json"))
print(f"final run of set-up {arm}, gate G2 as written: {rep(arm, turn='final')}")
d["history"][0]["heldout"]["top1"]["mean"] += 0.05; json.dump(d, open(f"{w}/moved.json", "w")); said = rep(arm, turn="final", report=f"{w}/moved.json"); print(f"final run that starts elsewhere: {said}")
if said == "accepted": bad.append("a final run that starts elsewhere")
T.INTO = {"val": 34, "test": 30}
f = f"{o}/exports/tune_B_100.npz"
T.people(f, "tune", f"{a}/stage353/s353_tune")
d = dict(np.load(f)); d["ids_train"] = d["ids_train"].copy(); d["ids_train"][0] = d["ids_val"][0]
np.savez(f"{w}/leak.npz", **d)
shutil.copytree(f"{a}/stage353/s353_tune", f"{w}/leakbank"); np.save(f"{w}/leakbank/train_ids.npy", d["ids_train"])
for where in (f"{w}/leakbank", f"{a}/stage353/s353_tune"):
    try: T.people(f"{w}/leak.npz", "tune", where); bad.append("a leak was not seen")
    except SystemExit as e: print("refused:", e)
c = json.load(open(f"{o}/choice.json"))
print("scores", c["scans"], "people", c["people"], "choice", c["choice"])
if c["choice"] != T.pick(c["score"]) or set(c["score"]) != set("ABCD"): bad.append("the choice is not the rule's")
# the choice pairs each code with its own person: codes made of what the measures are made of read them, the same codes given to other people do not
latent = json.load(open(f"{a}/bank_n4_96/latent.json"))
for x, turn in (("A", 5), ("B", 1), ("C", 0), ("D", 7)):
    e = dict(np.load(f"{o}/exports/tune_{x}_100.npz"))
    for s in ("train", "val", "test"):
        z = np.array([latent[p] for p in np.roll(e[f"ids_{s}"], turn)], np.float32)
        e[f"code_{s}"] = np.stack([np.tile(z, 26)[:, :512]] * 2)
    np.savez(f"{w}/known_{x}.npz", **e)
job = open(f"{H}/job_cpu404.sh").read()
env = dict(os.environ, PYTHONPATH=next(l for l in job.splitlines() if l.startswith("export PYTHONPATH=")).split("=", 1)[1].replace("$H", H).replace("$A", a).replace("$D", f"{o}/../.."))
flags = [y for f in ("adni", "anchors", "freesurfer", "manifest", "demographics", "apoe", "plasma", "mmse", "tables146", "tables173", "ashs") for y in (f"--{f}", "none")]
got = subprocess.run(["python", f"{H}/tune404.py", "choose", f"{w}/known.json", "--curves", f"{o}/curves", "--exports", *(f"{w}/known_{x}.npz" for x in "ABCD"),
                      "--measures", f"{o}/../../stage304/quick/measures.json", *flags, "--bank2", f"{a}/bank_n4_96"], env=env, capture_output=True, text=True)
print(got.stdout, got.stderr[-800:])
k = json.load(open(f"{w}/known.json")) if got.returncode == 0 else None
if not k or k["choice"] != "C" or k["score"]["C"] < 0.5 or max(k["score"][x] for x in "ABD") > 0.1: bad.append("the choice does not pair codes and people")
text = open(f"{o}/logs/choose.log").read() + open(f"{o}/choice.json").read()
if "made0" in text: bad.append("a person's name in the choice's outputs")
print("MOCK 404", "FAILS " + str(bad) if bad else "PASSES")
