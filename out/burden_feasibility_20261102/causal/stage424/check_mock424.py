"""Stage 424: what mock424.sh's folder must hold after its runs, and the choice in its three cases.   python check_mock424.py STAGE_OUT ADNI WORK   (from the made-up checkout, by mock424.sh)"""
import json, os, shutil, subprocess, sys
import numpy as np, torch
o, a, w = sys.argv[1:]
D = f"{o}/../.."; H = f"{D}/stage424"
sys.path[:0] = [H, f"{D}/stage353"]
import tune353 as T, tune424 as U
bad = []
name = {k: open(f"{o}/DONE_{k}").read().strip() for k in ("tune_E", "tune_F", "tune_H", "final_E_s42", "final_H_s42")}
for k in "EH":
    x, y = (torch.load(f, map_location="cpu", weights_only=False) for f in (f"{o}/runs/{name[f'tune_{k}']}/model_00100.pt", f"{w}/unbroken_{k}_j1p5_/model_00100.pt"))
    far = max(float((x[p][q].double() - y[p][q].double()).abs().max()) for p in ("model", "pool") for q in x[p] if x[p][q].numel())
    print(f"{k}, stopped and continued, against an unbroken run: largest difference in any weight {far:.1e}")
    if far > 1e-6: bad.append(f"{k}, stopped and continued, differs from an unbroken run")
REF = {("tune", "C"): "stage404/runs/adni_n4_96_s404tune_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s42", ("final", "C"): "stage404/runs/adni_n4_96_s404_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s42",
       ("tune", "A"): "runs/adni_n4_96_s353tune_uniform_lr3e4_predict0_c512_20k_j1p5_aerecon_scanonly_s42", ("final", "A"): "runs/adni_n4_96_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s42"}
def gate(k, as_arm=None, report=None, ref=None):
    turn, arm = k.split("_")[:2]; arm = as_arm or arm
    ref = ref or f"{a}/{REF[turn, 'A' if arm == 'H' else 'C']}/report.json"
    try: U.run(report or f"{o}/runs/{name[k]}/report.json", f"{o}/logs/{name[k]}.log", ref, turn, arm, "42", "100", "50", f"{w}/x.json"); return "accepted"
    except SystemExit as e: return f"refused: {str(e)[:230]}"
for k in name:
    said = gate(k); print(f"gate G2 as written, {k}: {said}")
    if said != "accepted" and "does not halve" not in said: bad.append(f"G2 on {k}")
for k, other in (("tune_E", "F"), ("tune_F", "E"), ("tune_H", "E"), ("tune_E", "H")):
    said = gate(k, other); print(f"{k} given as {other}: {said}")
    if said == "accepted": bad.append(f"{k} passed as {other}")
for k in ("tune_E", "tune_H"):
    said = gate(k, ref=f"{a}/{REF['final', 'A' if k[-1] == 'H' else 'C']}/report.json"); print(f"{k} against the final reference: {said}")
    if said == "accepted": bad.append("a reference of the other round")
    t = open(f"{o}/runs/{name[k]}/report.json").read()
    for old, new, what in (('"jitter": "1.5"', '"jitter": "3.0"', "other shifts"), ('"seed": "42"', '"seed": "1"', "another seed"), ('"weight_decay": "None"', '"weight_decay": "0.1"', "another weight decay")):
        assert t.count(old) == 1, old
        open(f"{w}/changed.json", "w").write(t.replace(old, new)); said = gate(k, report=f"{w}/changed.json"); print(f"{k} with {what}: {said}")
        if said == "accepted": bad.append(what)
    d = json.loads(t); d["history"].pop(); json.dump(d, open(f"{w}/changed.json", "w")); said = gate(k, report=f"{w}/changed.json"); print(f"{k} without its last evaluation: {said}")
    if said == "accepted": bad.append("a missing evaluation")
# a loss that does not halve
U.HALF = 1e-9; said = gate("tune_E"); print(f"a loss that does not fall enough: {said}"); U.HALF = 0.5
if "does not halve" not in said: bad.append("the halving gate")
# G3
T.INTO = {"val": 34, "test": 30}
f = f"{o}/exports/tune_E.npz"; T.people(f, "tune", f"{a}/stage353/s353_tune")
d = dict(np.load(f)); d["ids_train"] = d["ids_train"].copy(); d["ids_train"][0] = d["ids_val"][0]
np.savez(f"{w}/leak.npz", **d); shutil.copytree(f"{a}/stage353/s353_tune", f"{w}/leakbank"); np.save(f"{w}/leakbank/train_ids.npy", d["ids_train"])
for where in (f"{w}/leakbank", f"{a}/stage353/s353_tune"):
    try: T.people(f"{w}/leak.npz", "tune", where); bad.append("a leak was not seen")
    except SystemExit as e: print("refused:", e)
# the choice, in made-up codes with a known order: stage 404's and stage 353's own programs give the saved scores of D and of A, B, C, and this stage's must give them again
latent = json.load(open(f"{a}/bank_n4_96/latent.json"))
env = dict(os.environ, PYTHONPATH=next(l for l in open(f"{H}/job_cpu424.sh").read().splitlines() if l.startswith("export PYTHONPATH=")).split("=", 1)[1].replace("$H", H).replace("$A", a).replace("$D", D))
flags = [y for f in ("adni", "anchors", "freesurfer", "manifest", "demographics", "apoe", "plasma", "mmse", "tables146", "tables173", "ashs") for y in (f"--{f}", "none")] + ["--measures", f"{D}/stage304/quick/measures.json", "--bank2", f"{a}/bank_n4_96"]
base = dict(np.load(f"{o}/exports/tune_E.npz"))
def code(case, k, noise):
    e, r = dict(base), np.random.default_rng([424, ord(k)])
    for s in ("train", "val", "test"):
        z = np.array([latent[p] for p in e[f"ids_{s}"]], np.float32)
        e[f"code_{s}"] = np.stack([np.tile(z, 26)[:, :512] + noise * r.standard_normal((len(z), 512)).astype(np.float32) for _ in range(2)])
    np.savez(f"{w}/{case}_{k}.npz", **e); return f"{w}/{case}_{k}.npz"
go = lambda script, *args: subprocess.run(["python", script, "choose", *args], env=env, capture_output=True, text=True)
# noise of each made-up code (less noise reads more), and what must be chosen
CASES = {"nothing new": ({"A": 6, "B": 5, "C": 2, "D": 2, "E": 5, "H": 5}, "D", "C"), "E": ({"A": 6, "B": 5, "C": 2, "D": 4, "E": 2, "F": 4, "H": 5}, "E", "C"), "E and H": ({"A": 6, "B": 5, "C": 4, "D": 4, "E": 2, "H": 1.5}, "E", "H"),
         "F and H": ({"A": 6, "B": 5, "C": 4, "D": 5, "E": 4, "F": 2, "H": 1.5}, "F", "H")}
for case, (noise, con, auto) in CASES.items():
    tag = "case_" + case.replace(" ", "_"); f = {k: code(tag, k, v) for k, v in noise.items()}
    x = code(tag, "Z", 9)
    q = go(f"{D}/stage404/tune404.py", f"{w}/{tag}_404.json", "--curves", f"{a}/stage404/curves", "--exports", x, x, x, f["D"], *flags)
    p = go(f"{D}/stage353/tune353.py", f"{w}/{tag}_353.json", "--curves", f"{a}/stage353/curves", "--exports", f["A"], f["B"], f["C"], *flags)
    args = [f"{w}/{tag}.json", "--curves", f"{o}/curves", "--new", *(f"{k}={f[k]}" for k in "EFH" if k in f), "--d", f["D"], "--a", f["A"], "--b", f["B"], "--c", f["C"], "--saved404", f"{w}/{tag}_404.json", "--saved353", f"{w}/{tag}_353.json", *flags]
    got = go(f"{H}/tune424.py", *args)
    print(f"case '{case}':", " | ".join(l for l in got.stdout.splitlines()), got.stderr[-600:], q.stderr[-300:], p.stderr[-300:])
    try: have = json.load(open(f"{w}/{tag}.json"))
    except OSError: bad.append(f"case {case}: no choice"); continue
    if have["choice"] != {"contrastive": con, "autoencoder": auto} or have["saved scores again within"] > 1e-9: bad.append(f"case {case}: {have['choice']}, {have['saved scores again within']}")
    if "made0" in got.stdout + open(f"{w}/{tag}.json").read(): bad.append("a person's name in the choice's outputs")
# a new set-up that is ahead by less than .002 does not take a saved one's place; saved scores that do not come out again stop the job
if T.pick({"D": .378, "E": .3795, "F": .37}) != "D" or T.pick({"A": .33, "B": .33, "C": .34, "H": .3415}) != "C" or T.pick({"D": .378, "E": .3805, "F": .381}) != "E": bad.append("a tie")
s = json.load(open(f"{w}/{tag}_404.json")); s["score"]["D"] += 0.001; json.dump(s, open(f"{w}/moved.json", "w"))
args[args.index("--saved404") + 1] = f"{w}/moved.json"; got = go(f"{H}/tune424.py", *args); print("a saved score that differs by .001: refused:", got.stderr.strip()[-200:])
if got.returncode == 0: bad.append("a saved score that differs")
print("MOCK 424", "FAILS " + str(bad) if bad else "PASSES")
