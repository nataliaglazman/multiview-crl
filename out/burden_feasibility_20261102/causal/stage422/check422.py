"""Stage 422 part B: group-level checks of a training run (rules: RULES.md).

  python check422.py same KIND OLD_LOG OLD_REPORT NEW_LOG STEPS OUT.json      the saved partner's first steps come out again on the current scans
  python check422.py run KIND REPORT LOG PARTNER_REPORT STEPS EVERY OUT.json  the run is its partner's but for the scan set, and it learned
  python check422.py point REPORT BANK OUT_REPORT                              a copy of a report that reads another scan set (cross-reading)
"""
import json
import math
import re
import sys
from pathlib import Path

CLOSE, START = (.005, .02), .002
OWN = {"out", "bank"}


def trained_on(kind, log):
    """step -> the loss that trains this kind (the usual match, or rebuilding)."""
    word = {"usual": "global", "auto": "recon"}[kind]
    return {int(m[1]): float(m[2]) for m in re.finditer(rf"^step +(\d+) global .*?{word if word != 'global' else ''} ?([0-9.eE+-]+)(?= |$)", Path(log).read_text(errors="replace"), re.M)}


def start_of(report):
    return json.loads(Path(report).read_text())["history"][0]["heldout"]["heldout_loss"]


def same(kind, old_log, old_report, new_log, steps, out):
    old, new = trained_on(kind, old_log), trained_on(kind, new_log)
    at = range(50, int(steps) + 1, 50)
    if any(k not in x for x in (old, new) for k in at):
        sys.exit("a loss line is missing")
    first = [start_of(old_report), float(re.search(r"^step +0 val .*?held-out loss ([0-9.]+)", Path(new_log).read_text(errors="replace"), re.M)[1])]
    far = [k for k in at if abs(old[k] - new[k]) > max(CLOSE[0], CLOSE[1] * old[k])]
    good = not far and abs(first[0] - first[1]) <= START
    Path(out).write_text(json.dumps({"losses": {str(k): [old[k], new[k]] for k in at}, "before training": first, "passes": good}, indent=1))
    if not good:
        sys.exit(f"gate P fails: steps {far}, before training {first}")
    print("gate P passes: " + ", ".join(f"{k}: {old[k]:.3f} {new[k]:.3f}" for k in at))


def run(kind, report, log, partner, steps, every, out):
    steps, every = int(steps), int(every)
    mine, other = (json.loads(Path(f).read_text()) for f in (report, partner))
    a, b = mine["args"], other["args"]
    wrong = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if k not in OWN and str(a.get(k)) != str(b.get(k))}
    if wrong or not str(a["bank"]).endswith("bank_n4_192_aligned") or not str(b["bank"]).endswith("bank_n4_192"):
        sys.exit(f"the run differs from its partner in more than the scan set: {wrong}")
    rows, line = mine["history"], trained_on(kind, log)
    if [r["step"] for r in rows] != list(range(0, steps + 1, every)) or not all(math.isfinite(r["heldout"]["heldout_loss"]) for r in rows) or not all(map(math.isfinite, line.values())):
        sys.exit("evaluations are missing or not finite")
    if steps not in line or not line[steps] <= .5 * line[50]:
        sys.exit(f"it did not learn: loss {line.get(50)} at step 50, {line.get(steps)} at the end")
    curve = lambda r: [{"step": x["step"], "heldout_loss": x["heldout"]["heldout_loss"], "matched": x["heldout"]["top1"]["mean"]} for x in r["history"]]
    Path(out).write_text(json.dumps({"kind": kind, "lined up": curve(mine), "current": curve(other), "training": {str(k): line[k] for k in (50, steps // 2, steps)}}, indent=1))
    print(f"gate T passes; training loss {line[50]:.3f} at step 50, {line[steps]:.3f} at the end")


def point(report, bank, out):
    d = json.loads(Path(report).read_text())
    d["args"]["bank"] = bank
    Path(out).write_text(json.dumps(d))


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    {"same": same, "run": run, "point": point}[what](*rest)
