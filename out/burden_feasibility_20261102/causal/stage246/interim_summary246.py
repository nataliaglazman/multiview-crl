"""Stage 246's interim read at step 40,000 (NOTES.md, 18 Dec 17:05): gate I and a summary that names step 40,000.

score246.py ran unchanged with step 40,000 in the step-50,000 slot, so its arm B50 and contrast M50 are step 40,000.
Gate I: every step-20,000 line of early/rules.txt (gates, rules A, R, M, J, the described arms B, CV, C, H, their
contrasts, memorisation and the cohort readability) appears verbatim in the interim rules.txt. Described only.

  python interim_summary246.py EARLY_RULES INTERIM_RULES INTERIM_SCORE OUT
"""

import json
import sys
from pathlib import Path

CHECKED = ("gate ", "RULE ", "R, described", "READING", "   B:", "   CV:", "   C:", "   H:", "   B - CV", "   C - CV",
           "   H - CV", "   memorisation", "   cohort readability")
PASSES = {"B": 229, "B50": 458, "CV": 571}  # passes per person (NOTES.md); B50 is step 40,000 here


def fmt(d, signed=True):
    f = "{:+.3f}" if signed else "{:.3f}"
    if not d:
        return "n/a"
    return f.format(d["point"]) + (f" [{f.format(d['lo'])}, {f.format(d['hi'])}]" if "lo" in d else "")


def gate_i(early, interim):
    wanted = [l for l in early.splitlines() if l.startswith(CHECKED)]
    have = set(interim.splitlines())
    missing = [l for l in wanted if l not in have]
    return len(wanted), missing


def main(early_path, interim_path, score_path, out_path):
    early, interim = Path(early_path).read_text(), Path(interim_path).read_text()
    sc = json.loads(Path(score_path).read_text())
    n, missing = gate_i(early, interim)
    new, an = sc["new"], sc["anatomy"]
    lines = ["Stage 246, interim read at step 40,000 (described only; in score.json and rules.txt, arm B50, contrast M50",
             "and the line 'STEP 50,000' are step 40,000). Verdicts stay with step 20,000.",
             f"gate I (step-20,000 lines equal early/rules.txt): {'passes' if not missing else 'FAILS'} "
             f"({n - len(missing)} of {n})"]
    lines += [f"   not found: {l}" for l in missing]
    if sc.get("missing"):
        lines.append(f"missing exports: {sc['missing']}")
    lines += ["", f"{'':34}{'step 20,000 (B)':>22}{'step 40,000 (B50)':>22}{'CV':>10}",
              f"{'passes per person (about)':34}{PASSES['B']:>22}{PASSES['B50']:>22}{PASSES['CV']:>10}"]
    arms, deltas = new["arms"], new["deltas"]
    for key, label in (("a_new", "agreement a_new (new subjects)"), ("s", "shared content s")):
        lines.append(f"{label:34}" + "".join(f"{arms[x][key]['median']:>22.3f}" if x in arms else f"{'n/a':>22}"
                                              for x in ("B", "B50")) + f"{arms['CV'][key]['median']:>10.3f}")
    lines.append(f"{'D_A against CV':34}{fmt(deltas.get('B', {}).get('A')):>22}{fmt(deltas.get('B50', {}).get('A')):>22}")
    lines.append(f"{'D_s against CV':34}{fmt(deltas.get('B', {}).get('s')):>22}{fmt(deltas.get('B50', {}).get('s')):>22}")
    for table, label in (("whole", "whole table"), ("own", "own parts")):
        if table not in an:
            continue
        m, d = an[table]["M"], an[table]["delta"]
        lines.append(f"{'M, ' + label + ' (held out)':34}"
                     + "".join(f"{m[x]['heldout']['point']:>22.4f}" if x in m else f"{'n/a':>22}" for x in ("B", "B50"))
                     + f"{m['CV']['heldout']['point']:>10.4f}")
        lines.append(f"{'D_M against CV, ' + label:34}{fmt(d.get('M', {}).get('heldout')):>22}"
                     f"{fmt(d.get('M50', {}).get('heldout')):>22}")
    step = [l for l in interim.splitlines() if l.startswith("STEP 50,000")]
    if step:
        lines += ["", "score246.py's one-way line, read at step 40,000: " + step[0].replace("STEP 50,000", "STEP 40,000", 1)]
    Path(out_path).write_text("\n".join(lines) + "\n")
    return 0 if not missing else 2


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:5]))
