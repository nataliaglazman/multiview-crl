"""Stage 344 (rules: causal/stage344/NOTES.md): is a new 2 mm autoencoder run what it should be? Prints its own best step.

  python run344.py REPORT LOG PARTNER_REPORT SEED STEPS EVERY OUT.json

Its set-up must be its contrastive partner's (stage 333's S, same seed) but for --recon-only, and both must start as the same network. Writes the
two loss curves; the best step is the kept checkpoint with the lowest held-out rebuilding loss, the earlier on a tie (stage 313). Totals only.
"""
import json
import math
import re
import sys
from pathlib import Path

OWN = {"recon_only", "recon_weight", "out"}  # what may differ between the partners' arguments
START = 0.002


def main(report, log, partner, seed, steps, every, out):
    steps, every = int(steps), int(every)
    mine, other = (json.loads(Path(f).read_text()) for f in (report, partner))
    a, b = mine["args"], other["args"]
    wrong = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if k not in OWN and str(a.get(k)) != str(b.get(k))}
    if wrong or str(a.get("recon_only")) != "True" or str(b.get("recon_only")) == "True" or str(a.get("seed")) != seed:
        sys.exit(f"the two runs differ in more than the loss: {wrong}, seed {a.get('seed')}, recon only {a.get('recon_only')} and {b.get('recon_only')}")
    rows = mine["history"]
    if [r["step"] for r in rows] != list(range(0, steps + 1, every)) or not all(math.isfinite(r["heldout_recon"]) for r in rows):
        sys.exit(f"evaluations at {[r['step'] for r in rows]}, or a loss that is not finite")
    start = [x["history"][0]["heldout"]["heldout_loss"] for x in (mine, other)]
    if abs(start[0] - start[1]) > START:
        sys.exit(f"the two runs do not start as the same network: held-out matching loss {start[0]:.4f} and {start[1]:.4f}")
    text = Path(log).read_text(errors="replace")
    train = {int(m[1]): float(m[2]) for m in re.finditer(r"^step +(\d+) global [0-9.eE+-]+ recon ([0-9.eE+-]+)", text, re.M)}
    if 50 not in train or steps not in train:
        sys.exit("a line of the training loss is missing")
    best = min((r["heldout_recon"], r["step"]) for r in rows if r["step"] > 0)
    Path(out).write_text(json.dumps({"seed": int(seed), "stop": best[1], "lowest": best[0], "curve": {str(r["step"]): r["heldout_recon"] for r in rows},
                                     "training": {"first": train[50], "last": train[steps]}, "start": start}, indent=1))
    print(best[1])


if __name__ == "__main__":
    main(*sys.argv[1:])
