"""Stage 288's interim read (NOTES.md, "Interim read", written before the interim scoring ran).

score288.rules, unchanged, on a copy of the interim score.json from which the 256- and 128-unit contrastive sides are
dropped: their third seeds were still training (moved by Run:ai at 16:48), so no two-seed verdict is given at those
widths. The autoencoder at 256 and 128 units is kept and read.

    cd out/burden_feasibility_20261102/causal/stage288 && \
        PYTHONPATH=.:../stage260:../stage222:../stage251:../..:../../../regional_pilot_20261028/shim:../../../.. \
        ~/miniconda3/envs/monai_env/bin/python interim288.py interim/score.json interim/finals.txt \
        --summary interim/rules.txt --json interim/rules.json
"""

import argparse
import contextlib
import io
import json
import tempfile
from pathlib import Path

import score288 as P

HELD = {256: 1, 128: 2}  # width -> the seed still training
HELD_SIDES = {P.side("C", w) for w in HELD} | {P.side("C", w, True) for w in HELD}


def held(label):
    return P.side_of(label) in HELD_SIDES


def touches(pair):
    return bool(set(pair.split("-")) & HELD_SIDES)


def held_out(sc):
    """A copy of score.json without the held-out contrastive sides: codes, curves, stopping points, losses,
    memorisation, agreement cells and participation, anatomy rows and every difference that involves them (the
    cross comparisons at those widths included)."""
    sc = json.loads(json.dumps(sc))
    sc["loaded"] = [k for k in sc["loaded"] if not held(k)]
    sc["units"] = {k: v for k, v in sc["units"].items() if not held(k)}
    for key in ("curves", "stops", "losses"):
        sc[key] = {k: v for k, v in sc[key].items() if int(k.split("_")[0]) not in HELD}
    sc["memorisation"] = {k: v for k, v in sc.get("memorisation", {}).items() if k not in HELD_SIDES}
    ag = sc.get("agreement", {})
    ag["cells"] = {k: v for k, v in ag.get("cells", {}).items() if not touches(k)}
    ag["sides"] = {k: v for k, v in ag.get("sides", {}).items() if k not in HELD_SIDES}
    ag["participation"] = {k: v for k, v in ag.get("participation", {}).items() if not held(k)}
    sc.pop("pairs", None)
    for tb in P.TABLES:
        an = sc.get("anatomy", {}).get(tb)
        if an:
            an["M"] = {k: v for k, v in an["M"].items() if k not in HELD_SIDES}
            an["seeds"] = {k: v for k, v in an["seeds"].items() if not held(k)}
            an["diffs"] = {k: v for k, v in an["diffs"].items() if not touches(k)}
    sc["interim"] = {"held_out": sorted(HELD_SIDES), "still_training": {str(w): s for w, s in HELD.items()}}
    return sc


def interim(score_path, finals_path, summary_path=None, json_path=None):
    sc = held_out(json.loads(Path(score_path).read_text()))
    with tempfile.TemporaryDirectory() as tmp:
        held_path, text_path = Path(tmp) / "score_interim.json", Path(tmp) / "rules.txt"
        held_path.write_text(json.dumps(sc))
        with contextlib.redirect_stdout(io.StringIO()):
            v = P.rules(held_path, finals_path, text_path)
        lines = text_path.read_text().rstrip("\n").split("\n")
    out = ["INTERIM READ (causal/stage288/NOTES.md, \"Interim read\"): the 256- and 128-unit contrastive codes are held "
           "out (" + ", ".join(f"{w} units seed {s}" for w, s in HELD.items()) + " still training); the final read "
           "replaces this one", ""]
    noted, family = False, None
    for line in lines:
        if line.startswith(tuple(f"   C{w}_s" for w in HELD)):
            if not noted:
                out.append("   C256 and C128: held out of the interim read (their gate lines are not shown)")
                noted = True
            continue
        if line.startswith("FAMILY "):
            family = line.split()[1].rstrip(":")
        elif line.startswith("CONTRASTIVE AGAINST") or line == "described:":
            family = None
        if family == "C":
            for w, s in HELD.items():
                if line == f"   {w} units: not read (gate T)":
                    line = f"   {w} units: not read in the interim (seed {s} still training)"
            if line.startswith("   ANSWER, the loss:"):
                line += " (PROVISIONAL: 256 and 128 units not yet read)"
            elif line.startswith("   ANSWER, other measures:"):
                line += " (PROVISIONAL)"
        out.append(line)
    c = v.get("families", {}).get("C")
    if c:
        for w, s in HELD.items():
            c["widths"][w]["reading"] = f"not read in the interim (seed {s} still training)"
        v["answers"]["C"]["provisional"] = "256 and 128 units not yet read"
    v["interim"] = sc["interim"]
    text = "\n".join(out)
    print(text)
    if summary_path:
        Path(summary_path).write_text(text + "\n")
    if json_path:
        Path(json_path).write_text(json.dumps(v, indent=1, default=str) + "\n")
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("score")
    p.add_argument("finals")
    p.add_argument("--summary")
    p.add_argument("--json")
    a = p.parse_args()
    interim(a.score, a.finals, a.summary, a.json)


if __name__ == "__main__":
    main()
