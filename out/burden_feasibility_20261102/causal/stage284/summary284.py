"""Stage 284's reading (rules in causal/stage284/NOTES.md, written before the runs): the twenty 8-unit codes of E's
network on the scan alone (stage 277's s6-s15 and this stage's s16-s25) beside the frozen recipe's R8.

    python causal/stage284/summary284.py causal/stage284 [--json OUT.json]

Reads a20.json (stage 96's measure, the twenty E8 codes and R8 in one call: the kernel reading decides, the linear one
is beside it), each E run's log (gates T and L), stage 116's stored R8 verdicts (gate G) and stage 277's a8.json
(gate G2). Stage 277's summary277.py supplies the log gates, the row text and rule A.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage277"))
import summary277 as S7  # noqa: E402

D = S7.D
VIEWS = S7.VIEWS
OLD_SEEDS = S7.E8_SEEDS
NEW_SEEDS = tuple(range(16, 26))
SEEDS = OLD_SEEDS + NEW_SEEDS
R8_SEEDS = S7.R8_SEEDS
R8_FILE, R8_OLD = S7.STAGE116["r8"][:2]
RULE_A2 = {"reliable": "E's network makes the matched width reliable (C4 must be reworded)",
           "unresolved": "unresolved, and left so (no more seeds)",
           "no change": "no reliable change at the matched width (C4 stands for this network too)"}


def rule_a2(k):
    if k >= 17:
        return "reliable"
    return "unresolved" if k == 16 else "no change"


def gate_g(a, stored):
    """R8 must read as stage 116 stored it, code by code, in both readings."""
    problems = []
    for s in R8_SEEDS:
        new, old = a.get(f"r8_s{s}"), stored.get(f"{R8_OLD}_s{s}")
        if new is None or old is None:
            problems.append(f"r8_s{s} missing")
            continue
        for kind in ("kernel", "linear"):
            if new[f"holds_{kind}"] != old[f"holds_{kind}"]:
                problems.append(f"r8_s{s} {kind}: {new[f'holds_{kind}']} here, {old[f'holds_{kind}']} in stage 116")
    return problems


def gate_g2(a, a277):
    """Stage 277's ten E8 codes must read with stage 277's verdicts, code by code, in both readings; (problems, the
    largest change of a value)."""
    problems, largest = [], 0.0
    for s in OLD_SEEDS:
        label = f"e8_s{s}"
        new, old = a.get(label), a277.get(label)
        if new is None or old is None:
            problems.append(f"{label} missing")
            continue
        for kind in ("kernel", "linear"):
            if new[f"holds_{kind}"] != old[f"holds_{kind}"]:
                problems.append(f"{label} {kind}: {new[f'holds_{kind}']} here, {old[f'holds_{kind}']} in stage 277")
            for v in VIEWS:
                largest = max(largest, max(abs(x - y) for x, y in zip(new[v][kind], old[v][kind])))
    return problems, largest


def read(folder, logs=D / "logs", stage116=D / "causal" / "stage116", stage277=D / "causal" / "stage277"):
    """(result, text); result["readable"] is False when a gate stops the reading."""
    folder = Path(folder)
    lines = ["== Stage 284: E's network on the scan alone at 8 units, twenty seeds (stage 277's s6-s15 and s16-s25; PC "
             "3090) beside the frozen recipe (R8; A100s)",
             "   complete: kernel readout, the own-parts spectrum's last value and the ventricle-burden worst direction",
             "   >= .40 in both views (decides); holds: the same with the ridge readout (beside). Values T1/FLAIR"]
    path = folder / "a20.json"
    a = json.loads(path.read_text()) if path.exists() else {}
    result = {"readable": False}
    problems = gate_g(a, json.loads((Path(stage116) / R8_FILE).read_text()))
    if problems:
        lines += ["\nGATE G FAILS (R8 does not read as stage 116 stored it): " + "; ".join(problems), "NOT READ"]
        return result, "\n".join(lines) + "\n"
    lines.append("\ngate G passes: R8 reads as stage 116 stored it, code by code, in both readings")
    problems, largest = gate_g2(a, json.loads((Path(stage277) / "a8.json").read_text()))
    result["g2_largest_change"] = largest
    if problems:
        lines += ["GATE G2 FAILS (stage 277's codes do not read as stage 277 stored them): " + "; ".join(problems),
                  "NOT READ"]
        return result, "\n".join(lines) + "\n"
    lines.append(f"gate G2 passes: stage 277's ten codes read with its verdicts, code by code, in both readings "
                 f"(largest change of a value {largest:.1e})")
    runs = {}
    for s in SEEDS:
        log = Path(logs) / f"{S7.run_name(8, s)}.log"
        runs[s] = S7.log_gates(log.read_text() if log.exists() else "")
    missing = [s for s in SEEDS if not runs[s][0] or f"e8_s{s}" not in a]
    unlearned = [s for s in SEEDS if runs[s][0] and not runs[s][1]]
    complete = sorted({s for s in SEEDS if f"e8_s{s}" in a and a[f"e8_s{s}"]["holds_kernel"]} - set(unlearned))
    holds = sorted({s for s in SEEDS if f"e8_s{s}" in a and a[f"e8_s{s}"]["holds_linear"]} - set(unlearned))
    result.update({"missing": missing, "unlearned": unlearned, "complete": complete, "holds": holds})
    for title, seeds in (("stage 277's ten (seeds 6-15)", OLD_SEEDS), ("this stage's ten (seeds 16-25)", NEW_SEEDS)):
        lines.append(f"\n-- E8, {title}")
        for s in seeds:
            label = f"e8_s{s}"
            if label not in a:
                lines.append(f"  {label}  not scored")
                continue
            first, last = runs[s][2], runs[s][3]
            extra = f"  InfoNCE {first:.3f} -> {last:.3f}" if first is not None and last is not None else ""
            lines.append(S7.row_text(label, a[label]) + extra)
    lines.append("-- R8 (the recipe, seeds 6-15)")
    for s in R8_SEEDS:
        lines.append(S7.row_text(f"r8_s{s}", a[f"r8_s{s}"]))
    if missing:
        lines.append("\ngate T fails: not trained to 20,000 steps or not scored: " + ", ".join(f"s{s}" for s in missing))
    else:
        lines.append("\ngate T passes: all twenty runs trained to 20,000 steps and scored")
    if unlearned:
        lines.append("gate L fails for " + ", ".join(f"s{s}" for s in unlearned) + ": counted as not complete")
    else:
        lines.append("gate L passes: every run's training InfoNCE at step 20,000 is at most half its step-50 value")
    r8 = {k: sorted(s for s in R8_SEEDS if a[f"r8_s{s}"][f"holds_{k}"]) for k in ("kernel", "linear")}
    result["r8"] = r8
    if missing:
        lines.append("\nRULE A2 NOT READ (gate T)")
        return result, "\n".join(lines) + "\n"
    k20, l20 = len(complete), len(holds)
    k_new, l_new = len(set(complete) & set(NEW_SEEDS)), len(set(holds) & set(NEW_SEEDS))
    words = {"a2": rule_a2(k20), "a2_linear": rule_a2(l20), "new_alone": S7.rule_a(k_new),
             "new_alone_linear": S7.rule_a(l_new)}
    result.update({"k20": k20, "l20": l20, "k_new": k_new, "l_new": l_new, "words": words,
                   "answer": RULE_A2[words["a2"]], "readable": True})
    lines.append(f"\nRULE A2 (8 units, twenty seeds): {k20} of 20 complete ({k20 - k_new} of stage 277's ten, {k_new} of "
                 f"the new ten; R8: {len(r8['kernel'])} of 10): {RULE_A2[words['a2']]}")
    lines.append(f"   linear, beside: {l20} of 20 hold (R8: {len(r8['linear'])} of 10); the same cut reads "
                 f"\"{RULE_A2[words['a2_linear']]}\"")
    if words["a2"] != words["a2_linear"]:
        lines.append("   the two readings disagree; the kernel reading decides")
    lines.append(f"   described: the new ten alone by stage 277's rule A: {k_new} of 10, \"{S7.RULE_A[words['new_alone']]}\"")
    lines.append(f"\nTHE ANSWER: {result['answer']}")
    return result, "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    result, text = read(a.folder)
    print(text, end="")
    if a.json:
        a.json.write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
