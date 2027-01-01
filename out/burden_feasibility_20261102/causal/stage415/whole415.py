"""Stage 415 (rules: causal/stage415/NOTES.md): stage 333's 2 mm run with the small matches added.

  python whole415.py train WEIGHT BANK RUN cold STEPS EVERY ...        stage 415's warm.py first on PYTHONPATH, then stages 305 and 333; S415_BOXES names stage 212's boxes
  python whole415.py same OLD_LOG OLD_REPORT REPEAT_LOG OUT.json       gate P: weight 0 against stage 333's own first 500 steps
  python whole415.py check REPORT LOG PARTNER_REPORT SEED STEPS EVERY OUT.json      gate T: the run is stage 333's but for the small matches; writes its curves
Totals only.
"""
import json
import math
import re
import sys
from pathlib import Path

TRAINER_SHA = "f08825ef319e"  # stage 415's warm.py
NAMES = {"_small256w4_": 4.0, "_small256w0_": 0.0}
OWN = {"out", "small_matches"}  # what may differ from the partner's arguments
CLOSE, START = (.005, .02), .002


def train(weight, *arguments):
    import local415
    import whole333 as W

    named = [v for k, v in NAMES.items() if k in Path(arguments[1]).name]
    if named != [float(weight)]:
        raise SystemExit(f"REFUSED: {arguments[1]} is not named for weight {weight}")
    local415.WEIGHT, W.TRAINER_SHA = float(weight), TRAINER_SHA
    return W.train(list(arguments))


def losses(log):
    return {int(m[1]): (float(m[2]), float(m[3]) if m[3] else None) for m in re.finditer(r"^step +(\d+) global ([0-9.eE+-]+)(?: small ([0-9.eE+-]+))?", Path(log).read_text(errors="replace"), re.M)}


def same(old_log, old_report, repeat_log, out):
    old, new = losses(old_log), losses(repeat_log)
    steps = range(50, 501, 50)
    if any(k not in x for x in (old, new) for k in steps):
        sys.exit("a loss line is missing")
    first = [json.loads(Path(old_report).read_text())["history"][0]["heldout"]["heldout_loss"], float(re.search(r"^step +0 val .*?held-out loss ([0-9.]+)", Path(repeat_log).read_text(errors="replace"), re.M)[1])]
    far = [k for k in steps if abs(old[k][0] - new[k][0]) > max(CLOSE[0], CLOSE[1] * old[k][0])]
    Path(out).write_text(json.dumps({"losses": {str(k): [old[k][0], new[k][0]] for k in steps}, "before training": first, "passes": not far and abs(first[0] - first[1]) <= START}, indent=1))
    if far or abs(first[0] - first[1]) > START:
        sys.exit(f"gate P fails: steps {far}, before training {first}")
    print("gate P passes: " + ", ".join(f"{k}: {old[k][0]:.3f} {new[k][0]:.3f}" for k in steps))


def check(report, log, partner, seed, steps, every, out):
    steps, every = int(steps), int(every)
    mine, other = (json.loads(Path(f).read_text()) for f in (report, partner))
    a, b = mine["args"], other["args"]
    wrong = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if k not in OWN and str(a.get(k)) != str(b.get(k))}
    if wrong or a.get("small_matches") != "4.0" or str(a.get("seed")) != seed or "_j1p5_" not in b["out"]:
        sys.exit(f"the run differs from stage 333's in more than the small matches: {wrong}, {a.get('small_matches')}, seed {a.get('seed')}")
    rows = mine["history"]
    start = [x["history"][0]["heldout"]["heldout_loss"] for x in (mine, other)]
    if [r["step"] for r in rows] != list(range(0, steps + 1, every)) or abs(start[0] - start[1]) > START:
        sys.exit(f"evaluations at {[r['step'] for r in rows]}, held-out loss before training {start}")
    curve = [{"step": r["step"], "heldout_loss": r["heldout"]["heldout_loss"], "matched": r["heldout"]["top1"]["mean"], "matched, training people": r["heldout"]["train_top1"]["mean"],
              "effective_rank": r["heldout"]["effective_rank"], "small": r["small"]} for r in rows]
    line = losses(log)
    if not all(math.isfinite(r["heldout_loss"]) and math.isfinite(r["small"]["validation"]["loss"]) for r in curve) or steps not in line or line[steps][1] is None:
        sys.exit("a loss is missing or not finite")
    Path(out).write_text(json.dumps({"seed": int(seed), "curve": curve, "partner": [{"step": r["step"], "heldout_loss": r["heldout"]["heldout_loss"], "matched": r["heldout"]["top1"]["mean"]} for r in other["history"]],
                                     "training": {"usual match": [line[50][0], line[steps][0]], "small matches": [line[50][1], line[steps][1]]}}, indent=1))
    print("; ".join(f"step {r['step']}: right in a small match {r['small']['validation']['right']:.3f} (training people {r['small']['training']['right']:.3f})" for r in curve))


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    sys.exit({"train": train, "same": same, "check": check}[what](*rest))
