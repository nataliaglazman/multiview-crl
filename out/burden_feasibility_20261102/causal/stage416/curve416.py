"""Stage 416, gate G2 for one run, and its curve (group numbers only). Exits 1 with the reason if the run fails.
   python curve416.py ARM gPP REPORT LOG STEPS EVERY F16_REPORT F16_NETWORK OUT.json      ARM: L (goes on from F16's step 20,000) or X (i-Mix from step 0)"""
import json
import math
import re
import sys
from pathlib import Path

MAY_DIFFER = {"L": {"out", "steps", "init_run"}, "X": {"out", "steps", "imix"}}
TOP1, LOSS, F16_END = .01, .005, 20000


def row(r):
    h = r["heldout"]
    return {"step": r["step"], "new people matched": h["top1"]["mean"], "training people matched": h["train_top1"]["mean"], "loss on new people": h["heldout_loss"],
            "directions in use": (h["effective_rank"]["t1"] + h["effective_rank"]["flair"]) / 2, "training loss, clean": r["loss"].get("global")}


def examine(arm, g, report, log, steps, every, old_report, network, old_end=F16_END):
    """(what is wrong, or None; the curve)"""
    report, old = (json.loads(Path(f).read_text()) for f in (report, old_report))
    text, a, b = Path(log).read_text(errors="replace").replace("\x00", ""), report["args"], old["args"]
    curve, before = [row(r) for r in report["history"]], [row(r) for r in old["history"]]
    if not re.search(r"^DONE$", text, re.M):
        return "its log has no DONE", None
    if [r["step"] for r in curve] != list(range(0, steps + 1, every)):
        return f"its evaluations are at {[r['step'] for r in curve]}", None
    if not all(math.isfinite(v) for r in curve for k, v in r.items() if k != "training loss, clean" or r["step"] > 0 and v is not None):
        return "an evaluation is not finite", None
    if any(r["training loss, clean"] is None for r in curve[1:]):
        return "an evaluation lacks the clean training loss", None
    other = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if k not in MAY_DIFFER[arm] and a.get(k) != b.get(k)}
    if other:
        return f"its settings differ from F16's: {other}", None
    if a["steps"] != str(steps) or f"_F16_{g}_" not in a["out"] or f"_F16_{g}_" not in b["out"] or a["seed"] != "42" or b["steps"] != str(old_end):
        return f"it is another run: {a['steps']} steps, {Path(a['out']).name}", None
    starts, mixing = re.findall(r"^started from (\S+) saved at step (\d+) \(stage 416\)$", text, re.M), re.search(r"^i-Mix: one view mixed each step", text, re.M)
    if arm == "L":
        if a["init_run"] != str(network) or set(starts) != {(str(network), str(old_end))}:
            return f"its log or settings do not say that it started from {network}: {a['init_run']}, {starts}", None
        if mixing:
            return "a plain run mixed its views", None
    else:
        if a["init_run"] != "None" or starts:
            return "an i-Mix run did not start afresh", None
        if a["imix"] != "True" or not mixing:
            return "its log or settings do not say that it mixed a view", None
    at = {"L": old_end, "X": 0}[arm]
    first, same = curve[0], next(r for r in before if r["step"] == at)
    far = {k: abs(first[k] - same[k]) for k in ("new people matched", "loss on new people")}
    if far["new people matched"] > TOP1 or far["loss on new people"] > LOSS:
        return f"its step 0 is not F16's step {at}: {far}", None
    printed = [(int(s), float(v)) for s, v in re.findall(r"^step +(\d+) (?:imix [0-9.eE+-]+ )?global ([0-9.eE+-]+) ", text, re.M)]
    early = [p for p in printed if p[0] <= 1000]  # step 50; a later line only if a stopped job lost that one, which makes halving harder
    if not early:
        return "its log has no training loss from the first 1,000 steps", None
    if arm == "X" and not curve[-1]["training loss, clean"] <= early[0][1] / 2:
        return f"its clean training loss did not halve: {early[0][1]} at step {early[0][0]}, {curve[-1]['training loss, clean']:.3f} at the end", None
    return None, {"arm": arm, "region": g, "curve": curve, "F16": before, "first training loss": early[0], "distance of step 0 from F16": far}


def main():
    arm, g, report, log, steps, every, old_report, network, out, *end = sys.argv[1:]
    wrong, d = examine(arm, g, report, log, int(steps), int(every), old_report, network, *map(int, end))
    if wrong:
        sys.exit(f"G2 FAILS, {arm} {g}: {wrong}")
    Path(out).write_text(json.dumps(d, indent=1))
    print(f"G2 passes, {arm} {g}: step 0 within {max(d['distance of step 0 from F16'].values()):.4f} of F16")


if __name__ == "__main__":
    main()
