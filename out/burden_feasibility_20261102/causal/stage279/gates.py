"""Stage 279: gates B1-B3 for each built bank, read from gates.sh's outputs (rules in causal/stage279/NOTES.md,
amendment A1).

    python causal/stage279/gates.py [LETTER ...]        writes causal/stage279/gates.json and gates.txt
"""

import json
import sys
from pathlib import Path

S = Path(__file__).resolve().parent
D = S.parents[1]
DESIGNATED = {"s1": "sulcal", "s2": "sulcal", "t": "temporal", "v": "ventricle"}
DESIGNED = {"s1": ("equal", 0.05), "s2": ("below", 0.0165), "t": ("equal", 0.014), "v": ("below", 0.073)}
MAY_CHANGE = ("t", "v")  # a bank whose amplitude was raised after failing B3 keeps the class B2 measures
BELOW, EQUAL, BURDEN_WITHIN, OTHERS_E, READ = 0.5, 2.0, 0.05, 10.0, 0.52
VIEWS = ("T1", "FLAIR")


def bank_gates(letter, meta, effect, readable, main_burden):
    """The three gates of one bank from its build record, its image effects and its positive control."""
    part = DESIGNATED[letter]
    redrawn = {split: count for split, (count, _) in meta["redrawn_against_main_bank"].items()}
    parts = effect["parts"]
    rho = parts[part]["E"] / parts["burden"]["E"]
    measured = "below" if rho <= BELOW else "equal" if rho <= EQUAL else "above"
    designed, amplitude = DESIGNED[letter]
    changed = float(meta["amps"][part]) != amplitude
    class_ok = measured != "above" if (changed and letter in MAY_CHANGE) else measured == designed
    burden_same = abs(parts["burden"]["E"] / main_burden - 1) <= BURDEN_WITHIN
    others = min(parts[o]["E"] for o in parts if o not in (part, "burden"))
    read = readable["lower_view"][readable["names"].index(part)]
    row = {
        "designated": part, "amplitude": float(meta["amps"][part]), "amplitude_changed": changed,
        "B1": sum(redrawn.values()) == 0, "redrawn": redrawn,
        "B2": bool(class_ok and burden_same and others >= OTHERS_E), "class": measured, "designed_class": designed,
        "rho": rho, "burden_E_against_main": parts["burden"]["E"] / main_burden, "smallest_other_E": others,
        "E": {name: [parts[name][v]["E"] for v in VIEWS] for name in parts},
        "B3": read >= READ, "read_lower_view": read,
        "read": dict(zip(readable["names"], zip(*(readable["views"][v]["r2"] for v in VIEWS)))),
    }
    row["passes"] = row["B1"] and row["B2"] and row["B3"]
    return row


def show(letter, row):
    yes = lambda flag: "passes" if flag else "FAILS"  # noqa: E731
    lines = [f"bank {letter.upper()} ({row['designated']} x {row['amplitude']:g}): {yes(row['passes'])}",
             f"  B1 {yes(row['B1'])}: redrawn subjects " + ", ".join(f"{k} {v}" for k, v in row["redrawn"].items()),
             f"  B2 {yes(row['B2'])}: {row['designated']}'s E is {row['rho']:.2f} of burden's: {row['class']} "
             f"(designed {row['designed_class']}); burden's E is {row['burden_E_against_main']:.2f} of the main bank's; "
             f"smallest other part {row['smallest_other_E']:.1f}",
             "     E (T1 / FLAIR): " + ", ".join(f"{n} {a:.2f} / {b:.2f}" for n, (a, b) in
                                                 sorted(row["E"].items(), key=lambda kv: min(kv[1]))),
             f"  B3 {yes(row['B3'])}: {row['designated']}'s own part read from the scans at {row['read_lower_view']:.2f} "
             f"in the lower view (bar {READ})",
             "     read (T1 / FLAIR): " + ", ".join(f"{n} {a:.2f} / {b:.2f}" for n, (a, b) in row["read"].items())]
    return "\n".join(lines)


def main():
    letters = sys.argv[1:] or [d.name for d in sorted((S / "gates").iterdir()) if (d / "readable.json").exists()]
    main_burden = json.loads((D / "causal" / "stage278" / "effect.json").read_text())["parts"]["burden"]["E"]
    report, text = {}, []
    for letter in letters:
        record = D / f"bank_causal_nofield_fixedpos_s279{letter.split('_')[0]}" / "bank279.json"
        kept = S / "gates" / letter / "bank279.json"  # a dropped bank's folder is removed; its build record is kept here
        meta = json.loads((kept if kept.exists() else record).read_text())
        effect = json.loads((S / "gates" / letter / "effect.json").read_text())
        readable = json.loads((S / "gates" / letter / "readable.json").read_text())
        report[letter] = bank_gates(letter.split('_')[0], meta, effect, readable, main_burden)
        text.append(show(letter, report[letter]))
    (S / "gates.json").write_text(json.dumps(report, indent=1) + "\n")
    (S / "gates.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
