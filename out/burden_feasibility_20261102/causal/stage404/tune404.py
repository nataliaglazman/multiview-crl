"""Stage 404 (rules: causal/stage404/RULES.md): the check of each new run, and the choice of a set-up, for the contrastive model. Stage 353's tuning scans, reader and rule (tune353.py, imported). Prints
and writes group numbers only.

  python tune404.py run REPORT LOG S_REPORT ROUND ARM SEED STEPS EVERY OUT.json                              # inside the training job (gate G2)
  python tune404.py people EXPORT.npz ROUND BANK                                                             # inside the training job (gate G3)
  python tune404.py choose OUT.json --curves DIR --exports A.npz B.npz C.npz D.npz --measures F INPUT_FLAGS  # cluster, CPU
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

import tune353 as T

ARMS = {"A": {}, "B": {"lr": "0.0003"}, "C": {"tau": "0.05"}, "D": {"batch_size": "64", "code_neighbours": "63"}}
OFF = {"lr": "None", "tau": "None", "batch_size": "None"}  # the copy's options that S's trainer did not have, or left out
SAID = {"B": "learning rate 0.0003 (stage 353)", "C": "global InfoNCE temperature 0.05 scaled by 0.5", "D": "batch size 64 (stage 404)"}
TOP1, START, HALF = 0.01, 0.002, 0.5


def run(report, log, partner, turn, arm, seed, steps, every, out):
    steps, every = int(steps), int(every)
    mine, s = (json.loads(Path(f).read_text()) for f in (report, partner))
    a, b = mine["args"], s["args"]
    want = {**b, **OFF, **ARMS[arm], "out": a["out"], "bank": a["bank"]}
    wrong = {k: (a.get(k), want.get(k)) for k in sorted(set(a) | set(want)) if str(a.get(k)) != str(want.get(k))}
    bank = "s353_tune" if turn == "tune" else Path(b["bank"]).name
    if wrong or b["recon_only"] != "False" or a["seed"] != seed or Path(a["bank"]).name != bank or (b["steps"], b["every"]) != (str(steps), str(every)):
        sys.exit(f"the run differs from S in more than its set-up: {wrong}, seed {a['seed']}, {a['bank']}, {b['steps']} steps")
    rows = mine["history"]
    if [r["step"] for r in rows] != list(range(0, steps + 1, every)) or not all(math.isfinite(r["heldout"]["heldout_loss"]) for r in rows):
        sys.exit(f"evaluations at {[r['step'] for r in rows]}, or a loss that is not finite")
    first = [x["history"][0]["heldout"] for x in (mine, s)]
    start = {"new people matched": [f["top1"]["mean"] for f in first], "held-out loss": [f["heldout_loss"] for f in first]}
    if turn == "final":  # the same scans and people as S: the note to gate G2
        if abs(start["new people matched"][0] - start["new people matched"][1]) > TOP1:
            sys.exit(f"the run does not start as S does: new people matched {start['new people matched']}")
        if arm in "AB" and abs(start["held-out loss"][0] - start["held-out loss"][1]) > START:
            sys.exit(f"the run does not start as S does: held-out loss {start['held-out loss']}")
    text = Path(log).read_text(errors="replace")
    train = {int(m[1]): float(m[2]) for m in re.finditer(r"^step +(\d+) global ([0-9.eE+-]+)", text, re.M)}
    if 50 not in train or steps not in train:
        sys.exit("a line of the training loss is missing")
    if not train[steps] <= train[50] * HALF:
        sys.exit(f"the training loss does not halve: {train[50]:.3f} at step 50, {train[steps]:.3f} at the end")
    for k, line in SAID.items():
        if (line in text) != (arm == k):
            sys.exit(f"the log {'lacks' if arm == k else 'holds'}: {line}")
    if "reconstruction only" in text:
        sys.exit("the log is an autoencoder's")
    last = rows[-1]["heldout"]
    Path(out).write_text(json.dumps({"arm": arm, "seed": int(seed), "round": turn, "start": start, "training": {"first": train[50], "last": train[steps]},
                                     "curve": [{"step": r["step"], "held-out loss": r["heldout"]["heldout_loss"], "new people matched": r["heldout"]["top1"]["mean"],
                                                "training people matched": r["heldout"]["train_top1"]["mean"], "directions in use": float(np.mean(list(r["heldout"]["effective_rank"].values())))} for r in rows]}, indent=1))
    print(f"set-up {arm}, seed {seed}: matching loss in training {train[50]:.3f} -> {train[steps]:.3f}; at the end new people matched {last['top1']['mean']:.3f}, held-out loss {last['heldout_loss']:.3f}")


def choose(argv):
    import adni_anchors as A
    import bias304 as F
    import both304 as B
    import graph331 as G

    p = argparse.ArgumentParser()
    p.add_argument("out"), p.add_argument("--curves", required=True), p.add_argument("--exports", nargs=len(ARMS), required=True), p.add_argument("--measures", required=True)
    a = T.flagged(p).parse_args(argv)
    curves = {k: json.loads((Path(a.curves) / f"tune_{k}.json").read_text()) for k in ARMS}
    if any(c["arm"] != k or c["round"] != "tune" or c["seed"] != 42 for k, c in curves.items()):
        sys.exit("a curve is of another run")
    reps, ids = A.representations(dict(zip(ARMS, a.exports)), {}, [], None)
    names, rows, y, *_ = B.table("whole", ids, a)
    held, want = rows >= len(ids[0]), F.measures_of(a.measures)
    if (len(rows), int(held.sum())) != (T.WANT["people"], T.DRAW):
        sys.exit(f"{len(rows)} people, {int(held.sum())} left out")
    y = y[:, [names.index(x) for x in want]]
    y = (y - y.mean(0)) / y.std(0)
    out = {"people": [len(rows), int(held.sum())], "measures": want, "each": {k: T.score_of(reps[k], rows, y, held, G.read) for k in ARMS}, "curves": curves}
    mean = {k: {h: float(np.mean(v[h])) for h in T.HOWS} for k, v in out["each"].items()}
    out["scans"] = {k: {"one scan": (v["T1"] + v["FLAIR"]) / 2, "both scans": v["both"]} for k, v in mean.items()}
    out["score"] = {k: (v["one scan"] + v["both scans"]) / 2 for k, v in out["scans"].items()}
    if not all(math.isfinite(v) for v in out["score"].values()):
        sys.exit("a score is not finite")
    out["choice"] = T.pick(out["score"])
    out["new people matched before training"] = {k: c["start"]["new people matched"][0] for k, c in curves.items()}
    Path(a.out).write_text(json.dumps(out))
    for k, v in out["scans"].items():
        e = curves[k]["curve"][-1]
        print(f"SCORE {k}: one scan {v['one scan']:.4f}, both scans {v['both scans']:.4f}, mean {out['score'][k]:.4f}; at step {e['step']} new people matched {e['new people matched']:.3f}, "
              f"held-out loss {e['held-out loss']:.3f}, directions in use {e['directions in use']:.1f}")
    print("CHOICE", out["choice"])


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    {"run": run, "people": T.people, "choose": lambda *r: choose(list(r))}[what](*rest)
