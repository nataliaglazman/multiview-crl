"""Stage 352 (rules: NOTES.md): is a region's autoencoder run its contrastive partner's (stage 330, F16, same region and seed) but for the loss? Prints its own
best step and its partner's stop.

  python curve352.py REPORT LOG PARTNER_REPORT PARTNER_CURVE gPP SEED STEPS EVERY OUT.json

Settings may differ only in the loss, the run's folder and nothing else; both must start as the same network. Own best step: the kept checkpoint with the lowest
held-out rebuilding error, the earlier on a tie (stage 313). Totals only.
"""
import json
import math
import re
import sys
from pathlib import Path

OWN = {"recon_only", "recon_weight", "out"}
START = 0.002


def main(report, log, partner, partner_curve, region, seed, steps, every, out):
    steps, every = int(steps), int(every)
    mine, other = (json.loads(Path(f).read_text()) for f in (report, partner))
    theirs = json.loads(Path(partner_curve).read_text())
    a, b = mine["args"], other["args"]
    wrong = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if k not in OWN and str(a.get(k)) != str(b.get(k))}
    if wrong or str(a.get("recon_only")) != "True" or str(b.get("recon_only")) != "False" or str(a.get("seed")) != seed:
        sys.exit(f"the two runs differ in more than the loss: {wrong}, seed {a.get('seed')}, recon only {a.get('recon_only')} and {b.get('recon_only')}")
    if any(f"_F16_{region}_" not in x["out"] for x in (a, b)) or (theirs["arm"], theirs["region"], str(theirs["seed"])) != ("F16", region, seed):
        sys.exit("the partner is of another region, arm or seed")
    rows = mine["history"]
    if [r["step"] for r in rows] != list(range(0, steps + 1, every)) or not all(math.isfinite(r["heldout_recon"]) for r in rows):
        sys.exit(f"evaluations at {[r['step'] for r in rows]}, or an error that is not finite")
    start = [x["history"][0]["heldout"]["heldout_loss"] for x in (mine, other)]
    if abs(start[0] - start[1]) > START:
        sys.exit(f"the two runs do not start as the same network: held-out matching loss {start[0]:.4f} and {start[1]:.4f}")
    text = Path(log).read_text(errors="replace")
    if "decoder built for a window of 96 (stage 352)" not in text:
        sys.exit("the log does not say that the decoder fits the window")
    train = {int(m[1]): float(m[2]) for m in re.finditer(r"^step +(\d+) global [0-9.eE+-]+ recon ([0-9.eE+-]+)", text, re.M)}
    if 50 not in train or steps not in train:
        sys.exit("a line of the training loss is missing")
    best = min((r["heldout_recon"], r["step"]) for r in rows if r["step"] > 0)
    Path(out).write_text(json.dumps({"region": region, "seed": int(seed), "own": best[1], "partner": theirs["stop"], "lowest": best[0], "curve": {str(r["step"]): r["heldout_recon"] for r in rows},
                                     "matching loss, not trained": {str(r["step"]): r["heldout"]["heldout_loss"] for r in rows},
                                     "training": {"first": train[50], "last": train[steps]}, "start": start}, indent=1))
    print(best[1], theirs["stop"])


if __name__ == "__main__":
    main(*sys.argv[1:])
