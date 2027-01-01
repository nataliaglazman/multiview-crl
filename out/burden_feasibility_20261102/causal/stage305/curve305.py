"""Stage 305: one run's validation curve and stopping point (aggregates only). Prints the stopping point.

  python curve305.py REPORT.json LOG PARCEL SEED STEPS EVERY OUT.json

Stage 267's rule: among the checkpoints, the lowest held-out loss, the earlier on a tie. Refuses a curve that lacks an
evaluation. Also the training loss's 50-step averages at step 50 and at the end, from the log (named if it did not halve).
"""

import json
import math
import re
import sys


def main():
    report, log, parcel, seed, steps, every, out = sys.argv[1:]
    steps, every = int(steps), int(every)
    loaded = json.load(open(report))
    args = loaded["args"]
    want = {"content_units": "32", "cut_residual": "True", "backbone": "ae", "code_neighbours": "31", "seed": seed,
            "steps": str(steps), "t1key": "t1", "residual": "False", "real": "True"}
    wrong = {k: args.get(k) for k, v in want.items() if args.get(k) != v}
    if wrong or f"_geo16_{parcel}_" not in args["out"]:
        sys.exit(f"the report is of another command: {wrong or args['out']}")
    curve = [{"step": r["step"], "heldout_loss": r["heldout"]["heldout_loss"], "top1": r["heldout"]["top1"]["mean"],
              "train_top1": r["heldout"]["train_top1"]["mean"], "subjects": r["heldout"]["subjects"],
              "effective_rank": r["heldout"]["effective_rank"]} for r in loaded["history"]]
    if [r["step"] for r in curve] != list(range(0, steps + 1, every)):
        sys.exit(f"evaluations at {[r['step'] for r in curve]}")
    if not all(math.isfinite(r["heldout_loss"]) for r in curve):
        sys.exit("a held-out loss is not finite")
    loss = {int(m[1]): float(m[2]) for m in re.finditer(r"^step +(\d+) global ([0-9.eE+-]+)", open(log, errors="replace").read(), re.M)}
    stop = min((r["heldout_loss"], r["step"]) for r in curve if r["step"] > 0)[1]
    json.dump({"parcel": parcel, "seed": int(seed), "stop": stop, "curve": curve,
               "training_loss": {"first": loss.get(50), "last": loss.get(steps)}}, open(out, "w"), indent=1)
    print(stop)


if __name__ == "__main__":
    main()
