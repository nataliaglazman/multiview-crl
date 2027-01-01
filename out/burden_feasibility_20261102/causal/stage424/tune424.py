"""Stage 424 (rules: causal/stage424/RULES.md): the check of each new run, and the two choices of a set-up. After stage 404's tune404.py; the people check, the reader, the score and the rule that picks are stage
353's own functions (tune353.py, imported, unchanged). Prints and writes group numbers only.

  python tune424.py run REPORT LOG REFERENCE_REPORT ROUND ARM SEED STEPS EVERY OUT.json      # inside the training job (gate G2)
  python tune424.py people EXPORT.npz ROUND BANK                                             # inside the training job (gate G3)
  python tune424.py choose OUT.json --curves DIR --new E=E.npz H=H.npz [F=F.npz] --d D.npz --a A.npz --b B.npz --c C.npz --saved404 choice.json --saved353 choice.json --measures F INPUT_FLAGS
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

import tune353 as T

# what may differ from the reference run (E, F: stage 404's set-up D; H: stage 353's set-up C), besides the output folder
ARMS = {"E": {"batch_size": "128", "code_neighbours": "127"}, "F": {"batch_size": "256", "code_neighbours": "255"}, "H": {"batch_size": "64"}}
REFERENCE = {"E": {"batch_size": "64", "code_neighbours": "63", "recon_only": "False", "lr": "None", "tau": "None"}, "H": {"recon_only": "True", "uniform": "True", "lr": "0.0003"}}
REFERENCE["F"] = REFERENCE["E"]
OPTIONS = {"batch_size": "None"}  # an option that stage 353's trainer did not have
CONTRASTIVE, AUTOENCODER = ("D", "E", "F"), ("A", "B", "C", "H")  # in the order in which a tie is settled: a saved set-up keeps its place
HALF, SAME = 0.5, 1e-4


def run(report, log, reference, turn, arm, seed, steps, every, out):
    steps, every = int(steps), int(every)
    mine, ref = (json.loads(Path(f).read_text()) for f in (report, reference))
    a, b = mine["args"], {**OPTIONS, **ref["args"]}
    off = {k: b.get(k) for k, v in REFERENCE[arm].items() if str(b.get(k)) != v}
    if off or (b["steps"], b["every"], b["seed"]) != (str(steps), str(every), seed):
        sys.exit(f"the reference run is not the rules' one: {off}, {b['steps']} steps, seed {b['seed']}")
    want = {**b, **ARMS[arm], "out": a["out"]}
    wrong = {k: (a.get(k), want.get(k)) for k in sorted(set(a) | set(want)) if str(a.get(k)) != str(want.get(k))}
    bank = "s353_tune" if turn == "tune" else "bank_n4_96"
    if wrong or Path(a["bank"]).name != bank:
        sys.exit(f"the run differs from its reference in more than its batch size: {wrong}, {a['bank']}")
    rows, auto = mine["history"], arm == "H"
    held = [r["heldout_recon"] if auto else r["heldout"]["heldout_loss"] for r in rows]
    if [r["step"] for r in rows] != list(range(0, steps + 1, every)) or not all(math.isfinite(x) for x in held):
        sys.exit(f"evaluations at {[r['step'] for r in rows]}, or a loss that is not finite")
    text = Path(log).read_text(errors="replace")
    train = {int(m[1]): float(m[2]) for m in re.finditer(r"^step +(\d+) global [0-9.eE+-]+ recon ([0-9.eE+-]+)" if auto else r"^step +(\d+) global ([0-9.eE+-]+)", text, re.M)}
    if 50 not in train or steps not in train:
        sys.exit("a line of the training loss is missing")
    if not train[steps] <= train[50] * HALF:
        sys.exit(f"the training loss does not halve: {train[50]:.3f} at step 50, {train[steps]:.3f} at the end")
    for line, due in {f"batch size {ARMS[arm]['batch_size']} (stage 404)": True, "learning rate 0.0003 (stage 353)": auto, "reconstruction only (stage 222 A": auto}.items():
        if (line in text) != due:
            sys.exit(f"the log {'lacks' if due else 'holds'}: {line}")
    start = {"new people matched": [x["history"][0]["heldout"]["top1"]["mean"] for x in (mine, ref)]}  # described
    Path(out).write_text(json.dumps({"arm": arm, "seed": int(seed), "round": turn, "start": start, "training": {"first": train[50], "last": train[steps]},
                                     "curve": [{"step": r["step"], "loss on new people": x, "new people matched": r["heldout"]["top1"]["mean"], "training people matched": r["heldout"]["train_top1"]["mean"],
                                                "directions in use": float(np.mean(list(r["heldout"]["effective_rank"].values())))} for r, x in zip(rows, held)]}, indent=1))
    print(f"set-up {arm}, seed {seed}: {'rebuild' if auto else 'matching'} loss in training {train[50]:.3f} -> {train[steps]:.3f}; at the end loss on new people {held[-1]:.3f}, "
          f"new people matched {rows[-1]['heldout']['top1']['mean']:.3f}")


def choose(argv):
    import adni_anchors as A
    import bias304 as F
    import both304 as B
    import graph331 as G

    p = argparse.ArgumentParser()
    p.add_argument("out"), p.add_argument("--curves", required=True), p.add_argument("--new", nargs="+", required=True), p.add_argument("--measures", required=True)
    for k in ("a", "b", "c", "d", "saved404", "saved353"):
        p.add_argument(f"--{k}", required=True)
    a = T.flagged(p).parse_args(argv)
    new = dict(x.split("=", 1) for x in a.new)
    if set(new) - {"F"} != {"E", "H"}:
        sys.exit(f"new set-ups {sorted(new)}")
    exports = {"A": a.a, "B": a.b, "C": a.c, "D": a.d, **new}
    curves = {k: json.loads((Path(a.curves) / f"tune_{k}.json").read_text()) for k in new}
    if any(c["arm"] != k or c["round"] != "tune" or c["seed"] != 42 for k, c in curves.items()):
        sys.exit("a curve is of another run")
    reps, ids = A.representations(exports, {}, [], None)
    names, rows, y, *_ = B.table("whole", ids, a)
    held, want = rows >= len(ids[0]), F.measures_of(a.measures)
    if (len(rows), int(held.sum())) != (T.WANT["people"], T.DRAW):
        sys.exit(f"{len(rows)} people, {int(held.sum())} left out")
    y = y[:, [names.index(x) for x in want]]
    y = (y - y.mean(0)) / y.std(0)
    each = {k: T.score_of(reps[k], rows, y, held, G.read) for k in exports}
    mean = {k: {h: float(np.mean(v[h])) for h in T.HOWS} for k, v in each.items()}
    scans = {k: {"one scan": (v["T1"] + v["FLAIR"]) / 2, "both scans": v["both"]} for k, v in mean.items()}
    score = {k: (v["one scan"] + v["both scans"]) / 2 for k, v in scans.items()}
    if not all(math.isfinite(v) for v in score.values()):
        sys.exit("a score is not finite")
    saved = {k: json.loads(Path(f).read_text())["score"][k] for f, ks in ((a.saved404, "D"), (a.saved353, "ABC")) for k in ks}
    far = max(abs(score[k] - v) for k, v in saved.items())
    print(f"SAVED scores of stage 404's D and stage 353's A, B, C again within {far:.1e}")
    if far > SAME:
        sys.exit(f"the saved scores do not come out again: {({k: (score[k], v) for k, v in saved.items()})}")
    pick = lambda group: T.pick({k: score[k] for k in group if k in score})
    out = {"people": [len(rows), int(held.sum())], "measures": want, "each": each, "curves": curves, "scans": scans, "score": score, "saved scores again within": far,
           "choice": {"contrastive": pick(CONTRASTIVE), "autoencoder": pick(AUTOENCODER)}}
    if out["choice"]["autoencoder"] not in ("C", "H"):
        sys.exit("the autoencoder's choice is neither H nor stage 353's own")
    Path(a.out).write_text(json.dumps(out))
    for k, v in scans.items():
        e = curves[k]["curve"][-1] if k in curves else None
        print(f"SCORE {k}: one scan {v['one scan']:.4f}, both scans {v['both scans']:.4f}, mean {score[k]:.4f}" + (f"; at step {e['step']} new people matched {e['new people matched']:.3f}, loss on new people "
              f"{e['loss on new people']:.3f}, directions in use {e['directions in use']:.1f}" if e else "; saved"))
    for k, v in out["choice"].items():
        print(f"CHOICE {k} {v}")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    {"run": run, "people": T.people, "choose": lambda *r: choose(list(r))}[what](*rest)
