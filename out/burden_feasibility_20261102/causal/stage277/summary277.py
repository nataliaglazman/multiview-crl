"""Stage 277's reading (rules in causal/stage277/NOTES.md, written before the runs): E's network on the scan alone (E8,
E10) beside the frozen recipe (R8, R10) on the synthetic main bank.

    python causal/stage277/summary277.py causal/stage277 [--json OUT.json]

Reads a8.json and a10.json (stage 96's measure, both arms in one call each: the kernel reading decides, the linear one
is beside it), floors.json (the untrained twins, described), each E run's log (gates T and L) and stage 116's stored
reference verdicts (gate G).
"""

import argparse
import json
import re
import sys
from pathlib import Path

D = Path(__file__).resolve().parents[2]
VIEWS = ("T1", "FLAIR")
P = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_codebatch_predict0"
E8_SEEDS = tuple(range(6, 16))
E10_SEEDS = tuple(range(66, 76))
R8_SEEDS = E8_SEEDS
R10_SEEDS = (36, 37, 38, 39, 40) + E10_SEEDS
STAGE116 = {"r8": ("main8recipe.json", "main8recipe", R8_SEEDS), "r10": ("main10.json", "main10", R10_SEEDS)}
RULE_A = {"reliable": "E's network makes the matched width reliable (C4 must be reworded)",
          "unresolved": "unresolved",
          "no change": "no reliable change at the matched width (C4 stands for this network too)",
          "worse": "worse at the matched width than the recipe"}
RULE_B = {"stay": "wide codes stay complete (as the recipe's 15 of 15)",
          "unresolved": "unresolved",
          "loses": "E's network loses completeness at 10 units"}


def run_name(units, seed):
    return f"{P}_c{units}_20k_s{seed}"


def rule_a(k):
    if k >= 9:
        return "reliable"
    if k == 8:
        return "unresolved"
    return "no change" if k >= 3 else "worse"


def rule_b(k):
    if k >= 9:
        return "stay"
    return "unresolved" if k == 8 else "loses"


def answer(a, b):
    if a == "reliable" and b == "stay":
        return "E's network improves the synthetic outcome"
    if a == "no change" and b == "stay":
        return "no better"
    if a == "worse" or b == "loses":
        named = [w for w, on in (("worse at 8 units", a == "worse"), ("loses completeness at 10 units", b == "loses")) if on]
        return "worse (" + "; ".join(named) + ")"
    return f"as it stands: rule A {RULE_A[a]}; rule B {RULE_B[b]}"


LOSS = re.compile(r"^step\s+(\d+) global ([\d.]+)", flags=re.M)


def log_gates(text):
    """(trained, learned, loss at 50, loss at 20,000) from a run's log: T needs DONE after the step-20,000 evaluation;
    L needs the training InfoNCE at step 20,000 at most half its step-50 value (stage 222's L1)."""
    losses = {int(step): float(value) for step, value in LOSS.findall(text)}
    trained = text.rstrip().endswith("DONE") and re.search(r"^step 20000 code volume", text, flags=re.M) is not None
    first, last = losses.get(50), losses.get(20000)
    learned = first is not None and last is not None and last <= first / 2
    return trained, learned, first, last


def verdicts(rows, prefix, seeds, kind):
    return {s for s in seeds if rows[f"{prefix}_s{s}"][f"holds_{kind}"]}


def gate_g(a, stored):
    """The references must read as stage 116 stored them, code by code, in both readings."""
    problems = []
    for prefix, (_, old_prefix, seeds) in STAGE116.items():
        for s in seeds:
            new, old = a.get(f"{prefix}_s{s}"), stored[prefix].get(f"{old_prefix}_s{s}")
            if new is None or old is None:
                problems.append(f"{prefix}_s{s} missing")
                continue
            for kind in ("kernel", "linear"):
                if new[f"holds_{kind}"] != old[f"holds_{kind}"]:
                    problems.append(f"{prefix}_s{s} {kind}: {new[f'holds_{kind}']} here, {old[f'holds_{kind}']} in stage 116")
    return problems


def row_text(label, r):
    k = "/".join(f"{min(r[v]['kernel']):.2f}" for v in VIEWS)
    lin = "/".join(f"{min(r[v]['linear']):+.2f}" for v in VIEWS)
    last = "/".join(f"{r[v]['kernel'][0]:.2f}" for v in VIEWS)
    pair = "/".join(f"{r[v]['kernel'][1]:.2f}" for v in VIEWS)
    return (f"  {label:9s} {'complete' if r['holds_kernel'] else '   -    '} {'holds' if r['holds_linear'] else '  -  '}"
            f"  kernel last {last} pair {pair} (weaker {k})  linear weaker {lin}")


def read(folder, logs=D / "logs", stage116=D / "causal" / "stage116"):
    """(result, text); result["readable"] is False when a gate stops the reading."""
    folder = Path(folder)
    lines = ["== Stage 277: E's network on the scan alone (E8, E10; PC 3090) beside the frozen recipe (R8, R10; A100s)",
             "   complete: kernel readout, the own-parts spectrum's last value and the ventricle-burden worst direction",
             "   >= .40 in both views (decides); holds: the same with the ridge readout (beside). Values T1/FLAIR"]
    a = {}
    for name in ("a8.json", "a10.json"):
        if (folder / name).exists():
            a.update(json.loads((folder / name).read_text()))
    stored = {prefix: json.loads((stage116 / file).read_text()) for prefix, (file, _, _) in STAGE116.items()}
    result = {"readable": False}
    problems = gate_g(a, stored)
    if problems:
        lines.append("\nGATE G FAILS (the references do not read as stage 116 stored them): " + "; ".join(problems))
        lines.append("NOT READ")
        return result, "\n".join(lines) + "\n"
    lines.append("\ngate G passes: R8 and R10 read as stage 116 stored them, code by code, in both readings")
    runs = {}
    for units, seeds in ((8, E8_SEEDS), (10, E10_SEEDS)):
        for s in seeds:
            log = Path(logs) / f"{run_name(units, s)}.log"
            text = log.read_text() if log.exists() else ""
            runs[units, s] = log_gates(text)
    arms = {}
    for units, seeds, prefix in ((8, E8_SEEDS, "e8"), (10, E10_SEEDS, "e10")):
        missing = [s for s in seeds if not runs[units, s][0] or f"{prefix}_s{s}" not in a]
        unlearned = [s for s in seeds if runs[units, s][0] and not runs[units, s][1]]
        complete = {s for s in seeds if f"{prefix}_s{s}" in a and a[f"{prefix}_s{s}"]["holds_kernel"]} - set(unlearned)
        holds = {s for s in seeds if f"{prefix}_s{s}" in a and a[f"{prefix}_s{s}"]["holds_linear"]} - set(unlearned)
        arms[prefix] = {"missing": missing, "unlearned": unlearned, "complete": sorted(complete), "holds": sorted(holds)}
    for prefix, seeds, ref, ref_seeds in (("e8", E8_SEEDS, "r8", R8_SEEDS), ("e10", E10_SEEDS, "r10", R10_SEEDS)):
        lines.append(f"\n-- {prefix.upper()} (seeds {seeds[0]}-{seeds[-1]})")
        for s in seeds:
            if f"{prefix}_s{s}" in a:
                loss = runs[int(prefix[1:]), s]
                extra = f"  InfoNCE {loss[2]:.3f} -> {loss[3]:.3f}" if loss[2] is not None and loss[3] is not None else ""
                lines.append(row_text(f"{prefix}_s{s}", a[f"{prefix}_s{s}"]) + extra)
            else:
                lines.append(f"  {prefix}_s{s}  not scored")
        lines.append(f"-- {ref.upper()} (the recipe, seeds {', '.join(str(s) for s in ref_seeds)})")
        for s in ref_seeds:
            lines.append(row_text(f"{ref}_s{s}", a[f"{ref}_s{s}"]))
    gate_t = {p: not v["missing"] for p, v in arms.items()}
    for p, v in arms.items():
        if v["missing"]:
            lines.append(f"\ngate T fails for {p.upper()}: not trained to 20,000 steps or not scored: "
                         + ", ".join(f"s{s}" for s in v["missing"]))
        if v["unlearned"]:
            lines.append(f"gate L fails for {p.upper()} " + ", ".join(f"s{s}" for s in v["unlearned"])
                         + ": counted as not complete")
    if all(gate_t.values()):
        lines.append("\ngate T passes: all twenty runs trained to 20,000 steps and scored")
    if not any(v["unlearned"] for v in arms.values()):
        lines.append("gate L passes: every run's training InfoNCE at step 20,000 is at most half its step-50 value")
    r8 = {k: verdicts(a, "r8", R8_SEEDS, k) for k in ("kernel", "linear")}
    r10 = {k: verdicts(a, "r10", R10_SEEDS, k) for k in ("kernel", "linear")}
    result.update({"arms": arms, "gate_t": gate_t, "r8": {k: sorted(v) for k, v in r8.items()},
                   "r10": {k: sorted(v) for k, v in r10.items()}})
    words = {}
    if gate_t["e8"]:
        k8, l8 = len(arms["e8"]["complete"]), len(arms["e8"]["holds"])
        words["a"], words["a_linear"] = rule_a(k8), rule_a(l8)
        lines.append(f"\nRULE A (8 units): {k8} of 10 complete (R8: {len(r8['kernel'])} of 10): {RULE_A[words['a']]}")
        lines.append(f"   linear, beside: {l8} of 10 hold (R8: {len(r8['linear'])} of 10); the same cut reads "
                     f"\"{RULE_A[words['a_linear']]}\"")
    else:
        lines.append("\nRULE A NOT READ (gate T)")
    if gate_t["e10"]:
        k10, l10 = len(arms["e10"]["complete"]), len(arms["e10"]["holds"])
        words["b"], words["b_linear"] = rule_b(k10), rule_b(l10)
        lines.append(f"RULE B (10 units): {k10} of 10 complete (R10: {len(r10['kernel'])} of 15): {RULE_B[words['b']]}")
        lines.append(f"   linear, beside: {l10} of 10 hold (R10: {len(r10['linear'])} of 15); the same cut reads "
                     f"\"{RULE_B[words['b_linear']]}\"")
    else:
        lines.append("RULE B NOT READ (gate T)")
    for kind in ("a", "b"):
        if kind in words and words[kind] != words[f"{kind}_linear"]:
            lines.append(f"   rule {kind.upper()}: the two readings disagree; the kernel reading decides")
    if "a" in words and "b" in words:
        result["answer"] = answer(words["a"], words["b"])
        lines.append(f"\nTHE ANSWER: {result['answer']}")
        result["readable"] = True
    result["words"] = words
    floors_path = folder / "floors.json"
    if floors_path.exists():
        floors = json.loads(floors_path.read_text())
        lines.append("\nDescribed: the untrained twins (each E run's network at its own start)")
        for prefix, seeds in (("f8", E8_SEEDS), ("f10", E10_SEEDS)):
            rows = [floors[f"{prefix}_s{s}"] for s in seeds if f"{prefix}_s{s}" in floors]
            if rows:
                weaker = [min(min(r[v]["kernel"]) for v in VIEWS) for r in rows]
                lines.append(f"  {prefix}: complete {sum(r['holds_kernel'] for r in rows)} of {len(rows)}, hold "
                             f"{sum(r['holds_linear'] for r in rows)}; weaker kernel value {min(weaker):.2f} to "
                             f"{max(weaker):.2f}")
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
