"""Stage 333 (rules: causal/stage333/NOTES.md): R's recipe on the whole 2 mm scan, with the scans kept in the GPU's memory.

  python whole333.py train BANK RUN cold STEPS EVERY ...               stage 301's warm.py first on PYTHONPATH, then stage 305
  python whole333.py curve REPORT.json LOG SEED STEPS EVERY OUT.json   one of S's runs: its validation curve; prints the stopping point
  python whole333.py repeat R_LOG R_REPORT REPEAT_LOG S_REPORT OUT.json      gate P's numbers; prints them

train runs the checked trainer unchanged, with one thing replaced: the class it reads scans through (warm.Bank) is stage 305's
stand-in, with the whole box in place of a region. A run's name must state its shifts (_j3_ or _j1p5_). Totals only.
"""

import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

TRAINER_SHA = "74919e5963e4"  # stage 301's warm.py
SHIFTS = {"_j3_": 3.0, "_j1p5_": 1.5}  # voxels of 2 mm


def shift_named(name):
    found = [v for k, v in SHIFTS.items() if k in name]
    if len(found) != 1:
        raise SystemExit(f"REFUSED: {name} does not state its shifts")
    return found[0]


def train(arguments):
    import region305 as R
    import warm

    have = hashlib.sha256(Path(warm.__file__).read_bytes()).hexdigest()[:12]
    if have != TRAINER_SHA:
        raise SystemExit(f"REFUSED: {warm.__file__} is {have}, not stage 301's {TRAINER_SHA}")
    bank, run = arguments[0], Path(arguments[1])
    shift = float(arguments[arguments.index("--jitter") + 1])
    if shift != shift_named(run.name):
        raise SystemExit(f"REFUSED: {run.name} is not named for shifts of {shift}")
    t1key = arguments[arguments.index("--t1key") + 1]
    everything = np.ones(np.load(f"{bank}/train_{t1key}.npy", mmap_mode="r").shape[1:], bool)
    warm.Bank = R.region_bank(warm.Bank, everything)
    people = R.check(warm.Bank, everything, bank, t1key, warm.pick_device())
    print(f"whole scans, {everything.size} voxels, kept on the device: equal to the bank's on {people} people; shifts of up to {shift} voxels",
          flush=True)
    sys.argv = [warm.__file__, *arguments]
    return warm.main()


def loss_lines(log):
    return {int(m[1]): float(m[2]) for m in re.finditer(r"^step +(\d+) global ([0-9.eE+-]+)", Path(log).read_text(errors="replace"), re.M)}


def curve(report, log, seed, steps, every, out):
    steps, every = int(steps), int(every)
    loaded = json.loads(Path(report).read_text())
    args = loaded["args"]
    want = {"content_units": "512", "cut_residual": "True", "backbone": "ae", "code_neighbours": "31", "seed": seed, "steps": str(steps),
            "t1key": "t1", "residual": "False", "real": "True"}
    wrong = {k: args.get(k) for k, v in want.items() if str(args.get(k)) != v}
    if wrong or (float(args["jitter"]), float(args["rotate"])) != (1.5, 3.0) or not args["bank"].rstrip("/").endswith("bank_n4_96") or "_j1p5_" not in args["out"]:
        sys.exit(f"the report is of another command: {wrong}, shifts {args['jitter']}, turns {args['rotate']}, {args['bank']}, {args['out']}")
    rows = [{"step": r["step"], "heldout_loss": r["heldout"]["heldout_loss"], "top1": r["heldout"]["top1"]["mean"],
             "train_top1": r["heldout"]["train_top1"]["mean"], "effective_rank": r["heldout"]["effective_rank"]} for r in loaded["history"]]
    if [r["step"] for r in rows] != list(range(0, steps + 1, every)):
        sys.exit(f"evaluations at {[r['step'] for r in rows]}")
    if not all(math.isfinite(r["heldout_loss"]) for r in rows):
        sys.exit("a held-out loss is not finite")
    loss = loss_lines(log)
    stop = min((r["heldout_loss"], r["step"]) for r in rows if r["step"] > 0)[1]
    Path(out).write_text(json.dumps({"seed": int(seed), "stop": stop, "curve": rows, "training_loss": {"first": loss.get(50), "last": loss.get(steps)}}, indent=1))
    print(stop)


def repeat(r_log, r_report, repeat_log, s_report, out):
    """R's first 500 steps trained again by this stage's path, against R's own log; S's network before training against R's."""
    old, new = loss_lines(r_log), loss_lines(repeat_log)
    steps = range(50, 501, 50)
    if any(k not in x for x in (old, new) for k in steps):
        sys.exit("a loss line is missing")
    start = []
    for path in (r_report, s_report):
        first = json.loads(Path(path).read_text())["history"][0]
        if first["step"] != 0:
            sys.exit(f"{path} has no evaluation before training")
        start.append({"heldout_loss": first["heldout"]["heldout_loss"], "top1": first["heldout"]["top1"]["mean"]})
    found = {"losses": {str(k): [old[k], new[k]] for k in steps}, "start": dict(zip(("R", "S"), start))}
    Path(out).write_text(json.dumps(found, indent=1))
    print("losses of R and of its repeat: " + ", ".join(f"{k}: {old[k]:.3f} {new[k]:.3f}" for k in steps)
          + f"; held-out loss before training: R {start[0]['heldout_loss']:.6f}, S {start[1]['heldout_loss']:.6f}")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    sys.exit({"train": lambda *a: train(list(a)), "curve": curve, "repeat": repeat}[what](*rest))
