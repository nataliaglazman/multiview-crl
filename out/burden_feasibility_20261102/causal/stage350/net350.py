"""Stage 350 (rules: causal/stage350/NOTES.md): one more seed of stage 288's 32-unit whole-brain network, with the scans kept in the GPU's memory.

  python net350.py train BANK RUN cold STEPS EVERY ...                      stage 267's warm.py first on PYTHONPATH, then stage 305
  python net350.py repeat OLD_LOG OLD_REPORT NEW_LOG NEW_REPORT OUT.json    the start-up check; exit code 1 if it fails
  python net350.py curve OLD_REPORT REPORT LOG SEED STEPS EVERY OUT.json    a run's validation curve; prints its stopping point

train runs the very trainer of stage 288's runs with one thing replaced: the class it reads scans through is stage 305's stand-in with the
whole box in place of a region, which returns the same scans from the GPU. Totals only.
"""

import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

TRAINER_SHA = "cee2a4d38d02"  # stage 267's warm.py, which trained stage 288's networks
LOSS, LOSS_SHARE, START = 0.005, 0.02, 0.002  # stage 333's tolerances
FREE = ("seed", "out", "bank", "steps", "every")  # what may differ between two runs' saved commands; the last three are checked apart


def train(arguments):
    import region305 as R
    import warm

    have = hashlib.sha256(Path(warm.__file__).read_bytes()).hexdigest()[:12]
    if have != TRAINER_SHA:
        raise SystemExit(f"REFUSED: {warm.__file__} is {have}, not stage 267's {TRAINER_SHA}")
    bank, t1key = arguments[0], arguments[arguments.index("--t1key") + 1]
    everything = np.ones(np.load(f"{bank}/train_{t1key}.npy", mmap_mode="r").shape[1:], bool)
    warm.Bank = R.region_bank(warm.Bank, everything)
    people = R.check(warm.Bank, everything, bank, t1key, warm.pick_device())
    print(f"whole scans, {everything.size} voxels, kept on the device: equal to the bank's on {people} people; trainer {have}", flush=True)
    sys.argv = [warm.__file__, *arguments]
    return warm.main()


def loss_lines(log):
    return {int(m[1]): float(m[2]) for m in re.finditer(r"^step +(\d+) global ([0-9.eE+-]+)", Path(log).read_text(errors="replace"), re.M)}


def other_command(old, new):
    """What differs between two runs' saved commands, apart from FREE."""
    old, new = (json.loads(Path(p).read_text())["args"] for p in (old, new))
    return {k: (old.get(k), new.get(k)) for k in {*old, *new} - set(FREE) if old.get(k) != new.get(k)}


def repeat(old_log, old_report, new_log, new_report, out):
    old, new = loss_lines(old_log), loss_lines(new_log)
    steps, bad = range(50, 501, 50), []
    start = [json.loads(Path(p).read_text())["history"][0]["heldout"]["heldout_loss"] for p in (old_report, new_report)]
    for k in steps:
        if k not in old or k not in new or not abs(old[k] - new[k]) <= max(LOSS, LOSS_SHARE * old[k]):
            bad.append(f"step {k}: {old.get(k)} then, {new.get(k)} now")
    if not abs(start[0] - start[1]) <= START:
        bad.append(f"before training: {start[0]} then, {start[1]} now")
    if other_command(old_report, new_report):
        bad.append(f"another command: {other_command(old_report, new_report)}")
    Path(out).write_text(json.dumps({"losses": {str(k): [old.get(k), new.get(k)] for k in steps}, "start": start, "bad": bad}, indent=1))
    print("losses then and now: " + ", ".join(f"{k}: {old.get(k)} {new.get(k)}" for k in steps) + f"; before training {start[0]:.6f} {start[1]:.6f}")
    print("START-UP CHECK " + ("FAILS: " + "; ".join(bad) if bad else "PASSES"), flush=True)
    return int(bool(bad))


def curve(old_report, report, log, seed, steps, every, out):
    steps, every = int(steps), int(every)
    loaded, args = json.loads(Path(report).read_text()), json.loads(Path(report).read_text())["args"]
    wrong = other_command(old_report, report)
    if wrong or (args["seed"], args["steps"], args["every"]) != (seed, str(steps), str(every)) or not args["out"].endswith(f"_s{seed}") or not args["bank"].rstrip("/").endswith("bank_n4_96"):
        sys.exit(f"the report is of another command: {wrong}, seed {args['seed']}, {args['steps']} steps, {args['bank']}, {args['out']}")
    rows = [{"step": r["step"], "heldout_loss": r["heldout"]["heldout_loss"], "top1": r["heldout"]["top1"]["mean"],
             "train_top1": r["heldout"]["train_top1"]["mean"], "subjects": r["heldout"]["subjects"], "effective_rank": r["heldout"]["effective_rank"]} for r in loaded["history"]]
    if [r["step"] for r in rows] != list(range(0, steps + 1, every)):
        sys.exit(f"evaluations at {[r['step'] for r in rows]}")
    if not all(math.isfinite(r["heldout_loss"]) for r in rows):
        sys.exit("a held-out loss is not finite")
    loss = loss_lines(log)
    stop = min((r["heldout_loss"], r["step"]) for r in rows if r["step"] > 0)[1]
    Path(out).write_text(json.dumps({"seed": int(seed), "stop": stop, "curve": rows, "training_loss": {"first": loss.get(50), "last": loss.get(steps)}}, indent=1))
    print(stop)


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    sys.exit({"train": lambda *a: train(list(a)), "repeat": repeat, "curve": curve}[what](*rest))
