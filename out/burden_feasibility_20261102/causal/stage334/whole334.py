"""Stage 334 (rules: causal/stage334/NOTES.md): stage 333's training wrapper with two smaller sizes of random shift.

  python whole334.py train BANK RUN cold STEPS EVERY ...                     stage 333's train, unchanged (stage 301's warm.py first on PYTHONPATH)
  python whole334.py curve ARM REPORT.json LOG SEED STEPS EVERY OUT.json     one of the new runs: its validation curve; prints the stopping point
  python whole334.py repeat S_LOG S_REPORT REPEAT_LOG LOG REPORT OUT.json    gate P's numbers; prints them

A run's name must state its shifts: _j1p5_ (arm S), _j0p75_ (arm H) or _j0_ (arm Z). Totals only. PYTHONPATH also holds stage 333.
"""

import hashlib
import json
import math
import sys
from pathlib import Path

import whole333 as W

WRAPPER_SHA = "6d8974e37ec5"  # stage 333's whole333.py
ARMS = {"H": ("_j0p75_", 0.75), "Z": ("_j0_", 0.0)}  # voxels of 2 mm
W.SHIFTS = {"_j1p5_": 1.5, **dict(ARMS.values())}
STEPS = range(50, 501, 50)


def train(*arguments):
    have = hashlib.sha256(Path(W.__file__).read_bytes()).hexdigest()[:12]
    if have != WRAPPER_SHA:
        raise SystemExit(f"REFUSED: {W.__file__} is {have}, not stage 333's {WRAPPER_SHA}")
    return W.train(list(arguments))


def curve(arm, report, log, seed, steps, every, out):
    steps, every, (name, shift) = int(steps), int(every), ARMS[arm]
    loaded = json.loads(Path(report).read_text())
    args = loaded["args"]
    want = {"content_units": "512", "cut_residual": "True", "backbone": "ae", "code_neighbours": "31", "seed": seed, "steps": str(steps),
            "t1key": "t1", "residual": "False", "real": "True"}
    wrong = {k: args.get(k) for k, v in want.items() if str(args.get(k)) != v}
    if wrong or (float(args["jitter"]), float(args["rotate"])) != (shift, 3.0) or not args["bank"].rstrip("/").endswith("bank_n4_96") or name not in Path(args["out"]).name:
        sys.exit(f"the report is of another command: {wrong}, shifts {args['jitter']}, turns {args['rotate']}, {args['bank']}, {args['out']}")
    rows = [{"step": r["step"], "heldout_loss": r["heldout"]["heldout_loss"], "top1": r["heldout"]["top1"]["mean"],
             "train_top1": r["heldout"]["train_top1"]["mean"], "effective_rank": r["heldout"]["effective_rank"]} for r in loaded["history"]]
    if [r["step"] for r in rows] != list(range(0, steps + 1, every)):
        sys.exit(f"evaluations at {[r['step'] for r in rows]}")
    if not all(math.isfinite(r["heldout_loss"]) for r in rows):
        sys.exit("a held-out loss is not finite")
    loss = W.loss_lines(log)
    stop = min((r["heldout_loss"], r["step"]) for r in rows if r["step"] > 0)[1]
    Path(out).write_text(json.dumps({"arm": arm, "seed": int(seed), "stop": stop, "curve": rows, "training_loss": {"first": loss.get(50), "last": loss.get(steps)}}, indent=1))
    print(stop)


def repeat(s_log, s_report, repeat_log, own_log, own_report, out):
    """S's first 500 steps trained again by this job against S's own log, the new run's first losses beside them, and both networks before training."""
    logs = [W.loss_lines(x) for x in (s_log, repeat_log, own_log)]
    if any(k not in x for x in logs for k in STEPS):
        sys.exit("a loss line is missing")
    start = {}
    for name, path in (("S", s_report), ("new", own_report)):
        first = json.loads(Path(path).read_text())["history"][0]
        if first["step"] != 0:
            sys.exit(f"{path} has no evaluation before training")
        start[name] = {"heldout_loss": first["heldout"]["heldout_loss"], "top1": first["heldout"]["top1"]["mean"]}
    Path(out).write_text(json.dumps({"losses": {str(k): [x[k] for x in logs] for k in STEPS}, "start": start}, indent=1))
    print("losses of S, of its repeat and of the new run: " + ", ".join(f"{k}: " + " ".join(f"{x[k]:.3f}" for x in logs) for k in STEPS)
          + f"; held-out loss before training: S {start['S']['heldout_loss']:.6f}, the new run {start['new']['heldout_loss']:.6f}")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    sys.exit({"train": train, "curve": curve, "repeat": repeat}[what](*rest))
