"""Stage 426, gate G2 for one run, and its curve (group numbers only). Exits 1 with the reason if the run fails.   python curve426.py S|T gPP REPORT LOG STEPS EVERY F16_REPORT OUT.json"""
import json
import math
import re
import sys
from pathlib import Path

ADDED, NAMES = {"out", "small_matches", "resume_every"}, {"S": "own16w4", "T": "fine16w4"}
SAID = {"S": r"^small matches: 16 boxes, own scan, second look, weight 4\.0$", "T": r"^fine-detail task: \[(\d+), (\d+)\] patterns, weight 4\.0$"}
SETTINGS = {"S": r"{g}: 16 own boxes, own scan, second look, weight 4\.0", "T": r"{g}: fine detail as shown, patterns [0-9a-f]{{12}}, weight 4\.0"}
TOP1, LOSS = .01, .005


def row(r):
    h = r["heldout"]
    return {"step": r["step"], "new people matched": h["top1"]["mean"], "training people matched": h["train_top1"]["mean"], "loss on new people": h["heldout_loss"],
            "directions in use": (h["effective_rank"]["t1"] + h["effective_rank"]["flair"]) / 2, "training loss, usual match": r["loss"].get("global"), "training loss, addition": r["loss"].get("small"), "addition": r.get("small")}


def examine(arm, g, report, log, steps, every, old_report):
    """(what is wrong, or None; the curve)"""
    report, old = (json.loads(Path(f).read_text()) for f in (report, old_report))
    text, a, b = Path(log).read_text(errors="replace").replace("\x00", ""), report["args"], old["args"]
    curve, before = [row(r) for r in report["history"]], [row(r) for r in old["history"]]
    if not re.search(r"^DONE$", text, re.M):
        return "its log has no DONE", None
    if [r["step"] for r in curve] != list(range(0, steps + 1, every)) or [r["step"] for r in before] != [r["step"] for r in curve]:
        return f"its evaluations are at {[r['step'] for r in curve]}, F16's at {[r['step'] for r in before]}", None
    numbers = [v for r in curve for k, v in r.items() if k != "addition" and (r["step"] or not k.startswith("training loss"))] + [v for r in curve for who in (r["addition"] or {"": {"": None}}).values() for v in (who.values() if isinstance(who, dict) else [who])]
    if not all(v is not None and math.isfinite(v) for v in numbers):
        return "a number is missing or not finite", None
    other = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if k not in ADDED and a.get(k) != b.get(k)}
    if other:
        return f"its settings differ from F16's: {other}", None
    if f"_F16_{g}_{NAMES[arm]}_" not in a["out"] or f"_F16_{g}_codebatch_" not in b["out"] or a["seed"] != "42" or "small_matches" in b:
        return f"it is another run: {Path(a['out']).name}, {Path(b['out']).name}", None
    said = re.search(SAID[arm], text, re.M)
    if not said or not re.fullmatch(SETTINGS[arm].format(g=g), a.get("small_matches", "")):
        return f"its log or settings do not name the addition: {a.get('small_matches')}", None
    far = {k: abs(curve[0][k] - before[0][k]) for k in ("new people matched", "loss on new people")}
    if far["new people matched"] > TOP1 or far["loss on new people"] > LOSS:
        return f"its step 0 is not F16's: {far}", None
    early = [(int(s), float(v)) for s, v in re.findall(r"^step +(\d+) global ([0-9.eE+-]+) ", text, re.M) if int(s) <= 1000]  # step 50; a later line only if a stopped job lost that one, which makes halving harder
    if not early:
        return "its log has no training loss from the first 1,000 steps", None
    if not curve[-1]["training loss, usual match"] <= early[0][1] / 2:
        return f"its usual training loss did not halve: {early[0][1]} at step {early[0][0]}, {curve[-1]['training loss, usual match']:.3f} at the end", None
    return None, {"arm": arm, "region": g, "curve": curve, "F16": before, "first training loss": early[0], "distance of step 0 from F16": far, **({"patterns": [int(x) for x in said.groups()]} if arm == "T" else {})}


def main():
    arm, g, report, log, steps, every, old_report, out = sys.argv[1:]
    wrong, d = examine(arm, g, report, log, int(steps), int(every), old_report)
    if wrong:
        sys.exit(f"G2 FAILS, {arm} {g}: {wrong}")
    Path(out).write_text(json.dumps(d, indent=1))
    print(f"G2 passes, {arm} {g}: step 0 within {max(d['distance of step 0 from F16'].values()):.4f} of F16")


if __name__ == "__main__":
    main()
