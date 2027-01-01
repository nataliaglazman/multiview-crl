"""Stage 355, part 2, the pilot (rules: NOTES.md): the contrastive model and the autoencoder on the 2 mm scans with spots; which of them keeps the amount?

  python pilot355.py start RUN_FOLDER OUT_MODEL.pt                                              the run's network at step 0, built as its trainer builds it (the trainer's folder first on PYTHONPATH)
  python pilot355.py run REPORT LOG PARTNER_REPORT TAG SETUP STEPS EVERY OUT.json               a run's settings and its training loss
  python pilot355.py read OUT.npz TAG --adni A [--steps N --every N]                            the amount's own part, read from the codes of every saved step
  python pilot355.py rule OUT.json --adni A                                                     the gates and the pick

TAG: con_K or ae_K, K a number of spots, with x4 behind it at 4 times the contrast. nospot_S_s1 and so on: stage 333's and stage 344's networks, which never saw a spot.
What is trained next, and the pick, are in next355.py. The reader is stage 345's (stage 305's, five folds over all people), with 512 units in place of 32. Group results only.
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

from next355 import GAP, KEPT, pick, plan

UNITS, SEED, DRAWS, TRAINED, NOTHING, HALF = 512, 355, 1000, 42, 0.05, 0.5
SPLITS, VIEWS = ("train", "val", "test"), ("t1", "flair")
CONTROLS = {f"nospot_{k}_s{s}": (k, s) for k in "SQ" for s in (42, 1, 2)}
KINDS = {"A": "codebatch", "B": "uniform", "C": "uniform_lr3e4"}  # stage 353's three set-ups of the autoencoder
ALONE = {"uniform": "True", "code_batches": "0", "code_neighbours": "None"}
SETUPS = {"A": {}, "B": ALONE, "C": {**ALONE, "lr": "0.0003"}}


def run_name(tag, setup):
    kind, strength = tag.split("_")
    return f"adni_n4_96_spots{strength}_{'codebatch' if kind == 'con' else KINDS[setup]}_predict0_c512_20k_j1p5_{'aeenc' if kind == 'con' else 'aerecon'}_scanonly_s{TRAINED}"


# --- a run -----------------------------------------------------------------------------------------------------------


def start(run, out):
    """As stage 301's trainer: the seed, the encoder, the two-channel arm, then the residual channel cut away."""
    import torch
    import warm

    a = json.loads((Path(run) / "report.json").read_text())["args"]
    args = warm.run_args()
    if a["backbone"] != "ae" or a["cut_residual"] != "True" or a["residual"] == "True":
        raise SystemExit("REFUSED: not a scan-only run of E's network")
    torch.manual_seed(int(a["seed"]))
    model = warm.T.build_encoder(args)
    edge = int(np.load(f"{a['bank']}/train_{a['t1key']}.npy", mmap_mode="r").shape[-1])
    pool = warm.ae_arm(model, int(a["seed"]), 2, edge, int(a["content_units"]))
    warm.cut_residual_channel(model)
    torch.save({"model": model.state_dict(), "pool": pool.state_dict(), "step": 0}, out)


def run(report, log, partner, tag, setup, steps, every, out):
    steps, every, kind = int(steps), int(every), tag.split("_")[0]
    mine, other = (json.loads(Path(f).read_text()) for f in (report, partner))
    a, b = mine["args"], other["args"]
    want = {**b, **(SETUPS[setup] if kind == "ae" else {}), "out": a["out"], "bank": a["bank"], "steps": str(steps), "every": str(every)}
    wrong = {k: (a.get(k), want.get(k)) for k in sorted(set(a) | set(want)) if str(a.get(k)) != str(want.get(k))}
    strength = tag.split("_")[1]
    if wrong or str(a["seed"]) != str(TRAINED) or (str(a["recon_only"]) == "True") != (kind == "ae") or Path(a["bank"]).name != f"bank_spots{strength}" or Path(a["out"]).name != run_name(tag, setup):
        sys.exit(f"the run differs from its partner without spots in more than it should: {wrong}, seed {a['seed']}, {a['bank']}, {a['out']}")
    rows, text = mine["history"], Path(log).read_text(errors="replace")
    if [r["step"] for r in rows] != list(range(0, steps + 1, every)):
        sys.exit(f"evaluations at {[r['step'] for r in rows]}")
    if ("learning rate 0.0003 (stage 353)" in text) != (kind == "ae" and setup == "C"):
        sys.exit("the learning rate is not the set-up's")
    line = r"^step +(\d+) global ([0-9.eE+-]+)" if kind == "con" else r"^step +(\d+) global [0-9.eE+-]+ recon ([0-9.eE+-]+)"
    loss = {int(m[1]): float(m[2]) for m in re.finditer(line, text, re.M)}
    if not {50, steps} <= loss.keys() or not all(math.isfinite(v) for v in loss.values()):
        sys.exit("a line of the training loss is missing")
    Path(out).write_text(json.dumps({"tag": tag, "setup": setup if kind == "ae" else None, "training_loss": {"first": loss[50], "last": loss[steps]}, "start": rows[0]["heldout"]["heldout_loss"], "partner_start": other["history"][0]["heldout"]["heldout_loss"]}))
    print(f"{tag}: training loss {loss[50]:.3f} at step 50, {loss[steps]:.3f} at the end")


# --- the reads -------------------------------------------------------------------------------------------------------


def files_of(adni, tag, steps, every):
    if tag in CONTROLS:
        k, s = CONTROLS[tag]
        stage, last = ("stage333", "aeenc") if k == "S" else ("stage344", "aerecon")
        return {20000: adni / f"{stage}/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_{last}_scanonly_s{s}_step20000.npz"}
    return {k: adni / f"stage355/exports/{tag}_step{k:05d}.npz" for k in range(0, steps + 1, every)}


def read(out, tag, adni, steps, every):
    import code_to_code as T
    import core281
    import score260
    import score305
    import score345
    import spot340 as S
    import spots355

    score345.UNITS = UNITS
    n, volume, own, _ = spots355.people_of(adni)
    ids = {s: np.load(adni / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in SPLITS}
    predict, folds, m = score305.predict_blocks(UNITS + 1), T.fold_list(len(own)), len(own) - n
    rows = np.vstack([np.arange(m), np.random.default_rng(SEED).integers(m, size=(DRAWS, m))])
    score260.CURRENT["label"] = tag
    at, r = [], []
    for step, file in files_of(adni, tag, steps, every).items():
        both = score345.codes(file, step, ids)
        for v in range(2):
            _, p = core281.cross_predict(np.column_stack([both[v], volume]), own[:, None], folds, predict)
            r.append(S.r2(own[n:], p["kernel"][n:, 0], rows))
        at.append(step)
        print(f"{tag} step {step}: T1 {r[-2][0]:.3f}, FLAIR {r[-1][0]:.3f}", flush=True)
    if tag not in CONTROLS:
        (adni / f"stage355/lows/{tag}.json").write_text(json.dumps({"step": at[-1], "low": float(min(r[-2][0], r[-1][0]))}))
    np.savez(out, steps=at, r=np.array(r).reshape(len(at), 2, -1), people=[n, m])


# --- the rules -------------------------------------------------------------------------------------------------------


def parts(adni):
    out = {}
    for f in sorted((adni / "stage355/parts").glob("*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        with np.load(f) as z:
            out[f.stem] = {"steps": z["steps"].tolist(), "r": z["r"], "people": z["people"].tolist()}
    return out


def lows(got):
    return {t: float(g["r"][-1, :, 0].min()) for t, g in got.items() if t not in CONTROLS}


def ends(x):
    return [float(x[0]), *(float(q) for q in np.percentile(x[1:], [2.5, 97.5]))]


def rule(out, adni):
    check, got = json.loads((adni / "stage355/read.json").read_text()), parts(adni)
    low, bad = lows(got), []
    want, strengths = plan(check["pass"], low)
    if not want or set(want) != set(low) or not set(CONTROLS) <= set(got):
        raise SystemExit(f"REFUSED: the reads are not complete: wanted {want}, there are {sorted(got)}")
    for t in CONTROLS:
        if not got[t]["r"][-1, :, 0].max() <= NOTHING:
            bad.append(f"{t} never saw a spot and reads {got[t]['r'][-1, :, 0].max():.3f}")
    for t in want:
        loss = json.loads((adni / f"stage355/curves/{t}.json").read_text())["training_loss"]
        if got[t]["steps"][0] != 0 or got[t]["steps"][-1] != 20000:
            bad.append(f"{t} is not whole")
        if got[t]["r"][0, :, 0].min() >= KEPT:
            bad.append(f"the untrained network of {t} keeps the amount")
        if not loss["last"] <= HALF * loss["first"]:
            bad.append(f"the training loss of {t} did not halve ({loss['first']} -> {loss['last']})")
    best, gaps = pick(strengths, low)
    pairs = {t[4:]: ends(got[t]["r"][-1].min(0) - got["ae_" + t[4:]]["r"][-1].min(0)) for t in want if t.startswith("con_")}
    result = {"gates": bad, "passing": check["pass"], "low": low, "gaps": {str(k): v for k, v in gaps.items()}, "pairs": pairs, "pick": best, "described_only": not strengths, "people": got[want[0]]["people"],
              "reads": {t: {"steps": g["steps"], "t1": g["r"][:, 0, 0].tolist(), "flair": g["r"][:, 1, 0].tolist(), "last": [ends(g["r"][-1, v]) for v in range(2)]} for t, g in got.items()},
              "labelled": {k: v["r2"][0] for k, v in check["reads"].items()}}
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    show(result)


def show(r):
    e = lambda x: f"{x[0]:.2f} [{x[1]:.2f}, {x[2]:.2f}]"
    print("STAGE 355, the pilot, one seed. (A single 3 mm spot stopped twice in stage 340; in stage 345 no region network kept four of them at 1 mm.)")
    for x in r["gates"]:
        print("GATE FAILS:", x)
    if r["gates"]:
        return print("NOTHING IS READ")
    print("All gates pass.\n\nRead: R2 of the amount's own part, brain volume given, step 20,000\nspots | model | T1 | FLAIR | labelled reader T1, FLAIR")
    for t in r["low"]:
        k, c = t.split("_")
        known = ", ".join(f"{r['labelled'][f'{v}; {c}']:.2f}" for v in VIEWS) if f"t1; {c}" in r["labelled"] else "-"
        print(f"{c} | {'contrastive' if k == 'con' else 'autoencoder'} | {e(r['reads'][t]['last'][0])} | {e(r['reads'][t]['last'][1])} | {known}")
    for c, g in r["pairs"].items():
        print(f"gap at {c}: {g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}]")
    if r["described_only"]:
        print(f"THE PILOT ENDS: at {max(r['passing'])} spots the contrastive model reads under {KEPT:.2f}; the pair at 4 times the contrast is described only")
    elif r["pick"] is None:
        print(f"STOP: no gap reaches {GAP:.2f}")
    else:
        print(f"PICK: {r['pick']} spots")
    print("\nEvery saved step (T1 / FLAIR)")
    for t in r["low"]:
        x = r["reads"][t]
        print(f"{t}: " + "  ".join(f"{s // 1000}k {a:.2f}/{b:.2f}" for s, a, b in zip(x["steps"], x["t1"], x["flair"])))


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    if what in ("start", "run"):
        {"start": start, "run": run}[what](*rest)
    else:
        p = argparse.ArgumentParser()
        p.add_argument("out", type=Path, nargs="?")
        p.add_argument("tag", nargs="?")
        p.add_argument("--adni", type=Path, required=True)
        p.add_argument("--steps", type=int, default=20000)
        p.add_argument("--every", type=int, default=2000)
        a = p.parse_args(rest)
        {"read": lambda: read(a.out, a.tag, a.adni, a.steps, a.every), "rule": lambda: rule(a.out, a.adni)}[what]()
