"""Stage 443 (rules: causal/stage443/NOTES.md). The trainers are stage 276's and stage 421's, unchanged; this only checks them. Totals only.

  python check443.py same OLD_LOG OLD_REPORT REPEAT_LOG OUT.json       gate P: the first 500 steps of the saved 512-number run come out again on this machine
  python check443.py check REPORT LOG PARTNER_REPORT KIND UNITS SEED STEPS EVERY OUT.json      gate T: the run is the 512-number run's but for the size of the code; writes its curves; does it train normally?
"""
import json
import math
import re
import sys
from pathlib import Path

CLOSE, START = (.005, .02), .002
CHANCE = 1 / 32


def losses(log):
    """{step: {name: value}} of the trainer's lines."""
    out = {}
    for m in re.finditer(r"^step +(\d+) (global .*?) [0-9.]+s/step", Path(log).read_text(errors="replace"), re.M):
        x = m[2].split()
        out[int(m[1])] = dict(zip(x[::2], map(float, x[1::2])))
    return out


def same(old_log, old_report, repeat_log, out):
    old, new = losses(old_log), losses(repeat_log)
    steps, names = range(50, 501, 50), sorted(old.get(50, {}))
    if not names or any(set(x.get(k, {})) != set(names) for x in (old, new) for k in steps):
        sys.exit("a loss line is missing")
    first = [json.loads(Path(old_report).read_text())["history"][0]["heldout"]["heldout_loss"], float(re.search(r"^step +0 val .*?held-out loss ([0-9.]+)", Path(repeat_log).read_text(errors="replace"), re.M)[1])]
    far = [(n, k) for n in names for k in steps if abs(old[k][n] - new[k][n]) > max(CLOSE[0], CLOSE[1] * old[k][n])]
    good = not far and abs(first[0] - first[1]) <= START
    Path(out).write_text(json.dumps({"losses": {n: {str(k): [old[k][n], new[k][n]] for k in steps} for n in names}, "before training": first, "passes": good}, indent=1))
    if not good:
        sys.exit(f"gate P fails: {far}, before training {first}")
    print("gate P passes: " + "; ".join(n + " " + ", ".join(f"{k}: {old[k][n]:.3f} {new[k][n]:.3f}" for k in steps[::3]) for n in names))


def check(report, log, partner, kind, units, seed, steps, every, out):
    steps, every = int(steps), int(every)
    mine, other = (json.loads(Path(f).read_text()) for f in (report, partner))
    a, b = mine["args"], other["args"]
    wrong = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if k not in ("out", "content_units") and str(a.get(k)) != str(b.get(k))}
    if wrong or (str(a["content_units"]), str(b["content_units"]), str(a["seed"])) != (units, "512", seed) or a.get("small_matches") != {"small": "4.0", "one": None}[kind] or "_j3_aeenc5_" not in b["out"]:
        sys.exit(f"the run differs from its 512-number partner in more than the size: {wrong}, {a['content_units']} against {b['content_units']}, seed {a['seed']}, small matches {a.get('small_matches')}")
    rows, line = mine["history"], losses(log)
    if [r["step"] for r in rows] != list(range(0, steps + 1, every)) or steps not in line:
        sys.exit(f"evaluations at {[r['step'] for r in rows]}")
    curve = [{"step": r["step"], "heldout_loss": r["heldout"]["heldout_loss"], "matched": r["heldout"]["top1"]["mean"], "matched, training people": r["heldout"]["train_top1"]["mean"],
              "effective_rank": r["heldout"]["effective_rank"]} | ({"small": r["small"]} if kind == "small" else {}) for r in rows]
    if not all(math.isfinite(r["heldout_loss"]) for r in curve) or not all(math.isfinite(v) for v in line[steps].values()) or (kind == "small") != ("small" in line[steps]):
        sys.exit("a loss is missing or not finite")
    odd = []
    if min(r["heldout_loss"] for r in curve[1:]) >= curve[0]["heldout_loss"]:
        odd.append("the held-out match never got better than before training")
    if any(line[steps][n] >= line[50][n] for n in line[steps]):
        odd.append("a training loss did not fall")
    if kind == "small" and curve[1]["small"]["validation"]["right"] < 2 * CHANCE:
        odd.append("the small matches are hardly learned at the first evaluation")
    if curve[-1]["matched"] < .5 * other["history"][-1]["heldout"]["top1"]["mean"]:
        odd.append("it matches fewer than half as many people as with 512 numbers")
    Path(out).write_text(json.dumps({"kind": kind, "units": int(units), "seed": int(seed), "curve": curve, "training": {str(k): line[k] for k in (50, steps // 2, steps)}, "odd": odd}, indent=1))
    said = f"held-out loss {curve[0]['heldout_loss']:.3f} to {curve[-1]['heldout_loss']:.3f} (lowest {min(r['heldout_loss'] for r in curve):.3f}), matched {curve[-1]['matched']:.3f}, rank {curve[-1]['effective_rank']}"
    if kind == "small":
        said += f", right in a small match {curve[-1]['small']['validation']['right']:.3f} (training people {curve[-1]['small']['training']['right']:.3f})"
    print(said + ("; TRAINS NORMALLY" if not odd else "; LOOK AT THIS: " + "; ".join(odd)))


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    sys.exit({"same": same, "check": check}[what](*rest))
