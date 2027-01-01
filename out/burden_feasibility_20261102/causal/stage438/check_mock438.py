"""Stage 438: what mock438.sh's folder must hold after its runs, and gates G2 and G3 as written.   python check_mock438.py STAGE_OUT ADNI WORK   (from the made-up checkout, by mock438.sh)"""
import json
import shutil
import sys

import numpy as np
import torch

o, a, w = sys.argv[1:]
sys.path.insert(0, f"{o}/../../stage438")
import check438 as U  # noqa: E402

bad = []
name = {(m, s, n): open(f"{o}/DONE_{m}_{s}_s{n}").read().strip() for m in ("T", "AE") for s in "ab" for n in ("42", "1")}
load = lambda f: torch.load(f, map_location="cpu", weights_only=False)
largest = lambda x, y: max(float((x[p][q].double() - y[p][q].double()).abs().max()) for p in ("model", "pool") for q in x[p] if x[p][q].numel())
last = {k: load(f"{o}/runs/{v}/model_00100.pt") for k, v in name.items()}
for k in (("T", "a", "42"), ("AE", "b", "42")):
    far = largest(last[k], load(f"{w}/unbroken_{k[0]}_j1p5_/model_00100.pt"))
    print(f"{k}, stopped and continued, against an unbroken run: largest difference in any weight {far:.1e}")
    if far > 1e-6: bad.append(f"{k} differs from an unbroken run")
for m in ("T", "AE"):
    keys = [k for k in name if k[0] == m]
    near = min(largest(last[x], last[y]) for i, x in enumerate(keys) for y in keys[:i]); print(f"{m}: the four runs are four different networks, least largest difference {near:.2f}")
    if near < 1e-3: bad.append(f"{m}: two runs alike")
REF = {"T": "stage404/runs/adni_n4_96_s404_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s", "AE": "runs/adni_n4_96_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s"}


def gate(k, model=None, split=None, seed=None, report=None, ref=None):
    m, s, n = k
    try:
        U.run(report or f"{o}/runs/{name[k]}/report.json", f"{o}/logs/{name[k]}.log", ref or f"{a}/{REF[model or m]}{seed or n}/report.json", model or m, split or s, seed or n, "100", "50", f"{w}/x.json")
        return "accepted"
    except SystemExit as e:
        return f"refused: {str(e)[:260]}"


def refused(what, said, word="G2"):
    print(f"{what}: {said}")
    if not said.startswith("refused") or word not in said: bad.append(what)


for k in name:
    said = gate(k)
    if said != "accepted" and "does not halve" not in said: bad.append(f"G2 as written on {k}: {said}")
    print(f"G2 as written, {k}: {said}")
U.HALF = 0.95
for k in name:
    if gate(k) != "accepted": bad.append(f"G2 on {k}")
for k in (("T", "a", "42"), ("AE", "b", "42")):
    refused(f"{k} given as the other model", gate(k, model={"T": "AE", "AE": "T"}[k[0]]))
    refused(f"{k} given as the other split", gate(k, split={"a": "b", "b": "a"}[k[1]]))
    refused(f"{k} against the other seed's run", gate(k, seed="1"))
    t = open(f"{o}/runs/{name[k]}/report.json").read()
    for old, new, what in (('"jitter": "1.5"', '"jitter": "3.0"', "other shifts"), ('"seed": "42"', '"seed": "7"', "another seed"), ('"weight_decay": "None"', '"weight_decay": "0.1"', "another weight decay"), ('"jitter": "1.5"', '"jitter": "1.5", "new_option": "1"', "an option its reference has not"),
                           (f"stage418n2/{k[1]}/bank_n4_96", "bank_n4_96", "the paper-split scans"), *([('"batch_size": "64"', '"batch_size": "32"', "batches of 32")] if k[0] == "T" else [('"batch_size": "None"', '"batch_size": "64"', "batches of 64"), ('"lr": "0.0003"', '"lr": "0.0001"', "another learning rate")])):
        assert t.count(old) == 1, (k, old, t.count(old))
        open(f"{w}/changed.json", "w").write(t.replace(old, new)); refused(f"{k} with {what}", gate(k, report=f"{w}/changed.json"))
    d = json.loads(t); d["history"].pop(); json.dump(d, open(f"{w}/changed.json", "w")); refused(f"{k} without its last evaluation", gate(k, report=f"{w}/changed.json"))
    U.HALF = 1e-9; refused(f"{k}, a loss that does not fall enough", gate(k), "does not halve"); U.HALF = 0.95
U.TRAIN, U.NEW = 340, 34
f = f"{o}/exports/T_a_s42.npz"; U.people(f, f"{a}/stage418n2/a/bank_n4_96", f"{a}/stage418n2/a")


def people(*x):
    try: U.people(*x); return "accepted"
    except SystemExit as e: return f"refused: {e}"


refused("a's code with b's scans", people(f, f"{a}/stage418n2/b/bank_n4_96", f"{a}/stage418n2/a"), "G3")
refused("a's code with b's people table", people(f, f"{a}/stage418n2/a/bank_n4_96", f"{a}/stage418n2/b"), "G3")
d = dict(np.load(f)); d["ids_train"] = d["ids_train"].copy(); d["ids_train"][0] = d["ids_test"][0]; np.savez(f"{w}/leak.npz", **d)
shutil.copytree(f"{a}/stage418n2/a/bank_n4_96", f"{w}/leakbank"); np.save(f"{w}/leakbank/train_ids.npy", d["ids_train"])
refused("a test person trained on, in code and scans", people(f"{w}/leak.npz", f"{w}/leakbank", f"{a}/stage418n2/a"), "1 new people were trained on")
for m, s, n in name:
    who, bank = np.load(f"{o}/inner/{m}_{s}_s{n}/ids.npy"), [np.load(f"{a}/stage418n2/{s}/bank_n4_96/{x}_ids.npy") for x in ("train", "val", "test")]
    with np.load(f"{o}/inner/{m}_{s}_s{n}/n{n}.npz") as d, np.load(f"{o}/exports/{m}_{s}_s{n}.npz") as e:
        fine = d["p8"].shape == (2, 408, 8192) and np.isfinite(d["p8"]).all() and np.array_equal(d["code"], np.concatenate([e[f"code_{x}"] for x in ("train", "val", "test")], 1)) and np.array_equal(who, np.concatenate(bank))
    if not fine: bad.append(f"inner layer of {m} {s} {n}")
print("inner layer: eight files, 2 scans x 408 people x 8,192, the runs' own codes beside them")
said = [open(f"{w}/limit_{m}.log").read() for m in ("T", "AE")]
if not all("JOB FAILED hour limit" in s.splitlines()[-1] for s in said): bad.append("the hour limit")
print("MOCK 438", "FAILS " + str(bad) if bad else "PASSES")
