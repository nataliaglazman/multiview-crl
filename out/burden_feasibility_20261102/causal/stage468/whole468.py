"""Stage 468 (rules: NOTES.md): the two networks on stage 333's whole 2 mm scans.

  python whole468.py train ARM BANK RUN cold STEPS EVERY ...     ARM: S (content, style, swap) or R (content alone). This folder first on PYTHONPATH, then stages 305 and 333
  python whole468.py check ARM REPORT LOG PARTNER_REPORT STEPS EVERY OUT.json     the run is stage 333's of that seed but for the new terms; writes its curves
Totals only.
"""
import json
import math
import re
import sys
from pathlib import Path

TRAINER_SHA = "f05477c34dd1"  # this folder's warm.py
NAMES = {"S": "_style468_", "R": "_own468_"}
FLAGS = {"S": ["--recon-weight", "auto", "--style-units", "32"], "R": ["--recon-weight", "auto"]}
OWN = {"out", "recon_weight", "style_units"}
START = .002


def train(arm, *arguments):
    import whole333 as W

    if NAMES[arm] not in Path(arguments[1]).name or any(x.startswith(("--recon", "--style")) for x in arguments):
        raise SystemExit(f"REFUSED: {arguments[1]} is not named for {arm}, or the terms are set twice")
    W.TRAINER_SHA = TRAINER_SHA
    return W.train([*arguments, *FLAGS[arm]])


def check(arm, report, log, partner, steps, every, out):
    steps, every = int(steps), int(every)
    mine, other = (json.loads(Path(f).read_text()) for f in (report, partner))
    a, b = mine["args"], other["args"]
    wrong = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if k not in OWN and str(a.get(k)) != str(b.get(k))}
    if wrong or str(b.get("recon_weight")) != "None" or a["recon_weight"] != "auto" or a["style_units"] != {"S": "32", "R": "None"}[arm]:
        sys.exit(f"the run differs from its partner in more than the new terms: {wrong}")
    rows, start = mine["history"], [x["history"][0]["heldout"]["heldout_loss"] for x in (mine, other)]
    if [r["step"] for r in rows] != list(range(0, steps + 1, every)) or abs(start[0] - start[1]) > START:
        sys.exit(f"evaluations at {[r['step'] for r in rows]}, held-out loss before training {start}")
    text = Path(log).read_text(errors="replace")
    lines = {int(m[1]): m[2].split() for m in re.finditer(r"^step +(\d+) (global .*?) [0-9.]+s/step", text, re.M)}
    lines = {k: dict(zip(x[::2], map(float, x[1::2]))) for k, x in lines.items()}
    names = {"S": {"global", "own", "swap", "recon", "cs", "ss", "floor", "apart"}, "R": {"global", "recon"}}[arm]
    weights = {k: float(m[1]) for k, p in (("rebuilding", r"^reconstruction weight set at step 1 to ([0-9.eE+-]+)"), ("apart", r"^apart weight set at step 1 to ([0-9.eE+-]+)")) if (m := re.search(p, text, re.M))}
    if steps not in lines or any(set(x) != names or not all(map(math.isfinite, x.values())) for x in lines.values()) or set(weights) != ({"rebuilding", "apart"} if arm == "S" else {"rebuilding"}):
        sys.exit("a loss or a weight is missing or not finite")
    curve = [{"step": r["step"], "heldout_loss": r["heldout"]["heldout_loss"], "matched": r["heldout"]["top1"]["mean"], "unit r": r["heldout"]["cross_view_code_r"], "rebuilding": r["heldout_parts"]} for r in rows]
    if not all(math.isfinite(v) for r in curve for v in (r["heldout_loss"], *r["rebuilding"].values())):
        sys.exit("a held-out number is not finite")
    partners = [{"step": r["step"], "heldout_loss": r["heldout"]["heldout_loss"], "matched": r["heldout"]["top1"]["mean"], "unit r": r["heldout"]["cross_view_code_r"]} for r in other["history"]]
    Path(out).write_text(json.dumps({"arm": arm, "weights": weights, "curve": curve, "partner": partners, "training": {str(k): x for k, x in lines.items() if k == 50 or k % every == 0}}, indent=1))
    print(f"CHECK PASSES {arm}, weights {weights}")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    sys.exit({"train": train, "check": check}[what](*rest))
