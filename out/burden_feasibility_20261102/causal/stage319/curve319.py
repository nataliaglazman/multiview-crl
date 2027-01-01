"""Stage 319: one run's validation curve and stopping point (totals only). Prints the stopping point.

  python curve319.py REPORT.json ARM SEED STEPS EVERY OUT.json

Stages 267 and 272's rule: the evaluation with the lowest held-out loss, the earlier on a tie, never step 0. Refuses a
report of another command or a curve that lacks an evaluation.
"""

import json
import math
import sys


def main():
    report, arm, seed, steps, every, out = sys.argv[1:]
    steps, every = int(steps), int(every)
    loaded = json.load(open(report))
    args = loaded["args"]
    want = {"content_units": "512", "cut_residual": "True", "backbone": "ae", "code_neighbours": "31", "seed": seed,
            "steps": str(steps), "t1key": "t1", "residual": "False", "real": "True"}
    wrong = {k: args.get(k) for k, v in want.items() if args.get(k) != v}
    if wrong or f"_visits_{arm}_" not in args["out"]:
        sys.exit(f"the report is of another command: {wrong or args['out']}")
    curve = [{"step": r["step"], "loss": r["heldout"]["heldout_loss"], "rank": r["heldout"]["effective_rank"]}
             for r in loaded["history"]]
    if [r["step"] for r in curve] != list(range(0, steps + 1, every)):
        sys.exit(f"evaluations at {[r['step'] for r in curve]}")
    if not all(math.isfinite(r["loss"]) for r in curve):
        sys.exit("a held-out loss is not finite")
    best = min((r for r in curve if r["step"] > 0), key=lambda r: (r["loss"], r["step"]))
    json.dump({"arm": arm, "seed": int(seed), "stop": best["step"], "last": steps, "loss": best["loss"], "rank": best["rank"],
               "curve": curve}, open(out, "w"), indent=1)
    print(best["step"])


if __name__ == "__main__":
    main()
