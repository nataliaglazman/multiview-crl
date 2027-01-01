"""Stage 403 (stage 330's curve330.py for 64 code numbers; written by make_jobs403.py): one run's validation curve and stopping point (aggregates only). Prints the stopping point.

  python curve330.py REPORT.json LOG ARM gPP SEED STEPS EVERY OUT.json

Stage 267's rule: among the checkpoints, the lowest held-out loss, the earlier on a tie. Refuses a curve that lacks an
evaluation. Also the training loss's 50-step averages at step 50 and at the end, from the log (named if it did not halve).
As stage 305's curve305.py, with the arm and the 1 mm bank.
"""

import json
import math
import re
import sys


def main():
    report, log, arm, region, seed, steps, every, out = sys.argv[1:]
    steps, every = int(steps), int(every)
    loaded = json.load(open(report))
    args = loaded["args"]
    want = {"content_units": "64", "cut_residual": "True", "backbone": "ae", "code_neighbours": "31", "seed": seed,
            "steps": str(steps), "t1key": "t1", "residual": "False", "real": "True", "jitter": "3", "rotate": "3"}
    wrong = {k: args.get(k) for k, v in want.items() if str(args.get(k)).removesuffix(".0") != v}
    if wrong or f"_{arm}_{region}_" not in args["out"] or not args["bank"].rstrip("/").endswith("bank_n4_192"):
        sys.exit(f"the report is of another command: {wrong or (args['out'], args['bank'])}")
    curve = [{"step": r["step"], "heldout_loss": r["heldout"]["heldout_loss"], "top1": r["heldout"]["top1"]["mean"],
              "train_top1": r["heldout"]["train_top1"]["mean"], "subjects": r["heldout"]["subjects"],
              "effective_rank": r["heldout"]["effective_rank"]} for r in loaded["history"]]
    if [r["step"] for r in curve] != list(range(0, steps + 1, every)):
        sys.exit(f"evaluations at {[r['step'] for r in curve]}")
    if not all(math.isfinite(r["heldout_loss"]) for r in curve):
        sys.exit("a held-out loss is not finite")
    loss = {int(m[1]): float(m[2]) for m in re.finditer(r"^step +(\d+) global ([0-9.eE+-]+)", open(log, errors="replace").read(), re.M)}
    stop = min((r["heldout_loss"], r["step"]) for r in curve if r["step"] > 0)[1]
    json.dump({"arm": arm, "region": region, "seed": int(seed), "stop": stop, "curve": curve,
               "training_loss": {"first": loss.get(50), "last": loss.get(steps)}}, open(out, "w"), indent=1)
    print(stop)


if __name__ == "__main__":
    main()
