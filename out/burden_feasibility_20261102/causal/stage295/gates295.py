"""Stage 295: gates B0-B3 for each built bank, read from gates295.sh's outputs (rules in causal/stage295/NOTES.md).

    python causal/stage295/gates295.py [LETTER ...]        writes causal/stage295/gates.json and gates.txt

B0: build279.py is the committed file and its test passes again. B1: no subject's latents differ from the main
bank's. B2: burden's image effect within 5% of the main bank's; sulcal's between S1's and the main bank's, rising
with the dose. B3: readable.py reads sulcal's own part from the scans at .52 or more in the lower view.
"""

import json
import sys
from pathlib import Path

S = Path(__file__).resolve().parent
D = S.parents[1]
DOSE = {"a10": 0.1, "a20": 0.2, "a40": 0.4, "a63": 0.6324555320336759}  # a63: the rules' one more dose, sqrt(.4 * 1)
BURDEN_WITHIN, READ = 0.05, 0.52
VIEWS = ("T1", "FLAIR")


def b0(text):
    """The builder is the committed file and unittest's last word is OK."""
    lines = text.strip().splitlines()
    return bool(lines) and "is the committed file" in lines[0] and lines[-1].strip().startswith("OK")


def bank_gates(letter, meta, effect, readable, main, s1_sulcal):
    """B1-B3 of one bank but for B2's order across doses, which `in_order` adds."""
    parts = effect["parts"]
    redrawn = {split: count for split, (count, _) in meta["redrawn_against_main_bank"].items()}
    burden = parts["burden"]["E"] / main["burden"]
    sulcal = parts["sulcal"]["E"]
    read = readable["lower_view"][readable["names"].index("sulcal")]
    return {
        "dose": DOSE[letter], "amps": meta["amps"],
        "B1": sum(redrawn.values()) == 0 and meta["amps"] == {"sulcal": DOSE[letter]}, "redrawn": redrawn,
        "burden_E_against_main": burden, "sulcal_E": sulcal,
        "between": bool(s1_sulcal < sulcal < main["sulcal"]), "burden_same": bool(abs(burden - 1) <= BURDEN_WITHIN),
        "E": {name: [parts[name][v]["E"] for v in VIEWS] for name in parts},
        "B3": bool(read >= READ), "read_lower_view": read,
        "read": dict(zip(readable["names"], zip(*(readable["views"][v]["r2"] for v in VIEWS)))),
    }


def in_order(report):
    """B2's last clause: over the banks measured, sulcal's image effect rises with the dose."""
    letters = sorted(report, key=lambda k: report[k]["dose"])
    for i, letter in enumerate(letters):
        mine = report[letter]["sulcal_E"]
        report[letter]["rises"] = bool(all(report[o]["sulcal_E"] < mine for o in letters[:i])
                                       and all(report[o]["sulcal_E"] > mine for o in letters[i + 1:]))
    return report


def finish(report, b0_ok):
    for row in in_order(report).values():
        row["B0"] = b0_ok
        row["B2"] = bool(row["burden_same"] and row["between"] and row["rises"])
        row["passes"] = bool(row["B0"] and row["B1"] and row["B2"] and row["B3"])
    return report


def show(letter, row, main, s1_sulcal):
    yes = lambda flag: "passes" if flag else "FAILS"  # noqa: E731
    return "\n".join([
        f"bank {letter.upper()} (sulcal x {row['dose']:g}): {yes(row['passes'])}",
        f"  B0 {yes(row['B0'])}: build279.py is the committed file and its test passes again",
        f"  B1 {yes(row['B1'])}: redrawn subjects " + ", ".join(f"{k} {v}" for k, v in row["redrawn"].items()),
        f"  B2 {yes(row['B2'])}: burden's E is {row['burden_E_against_main']:.3f} of the main bank's; sulcal's E "
        f"{row['sulcal_E']:.2f} (S1 {s1_sulcal:.2f}, main bank {main['sulcal']:.1f}; "
        f"{row['sulcal_E'] / main['burden']:.1f} times burden's); rises with the dose: {row['rises']}",
        "     E (T1 / FLAIR): " + ", ".join(f"{n} {a:.2f} / {b:.2f}" for n, (a, b) in
                                            sorted(row["E"].items(), key=lambda kv: min(kv[1]))),
        f"  B3 {yes(row['B3'])}: sulcal's own part read from the scans at {row['read_lower_view']:.2f} in the lower "
        f"view (bar {READ})",
        "     read (T1 / FLAIR): " + ", ".join(f"{n} {a:.2f} / {b:.2f}" for n, (a, b) in row["read"].items()),
    ])


def main():
    letters = sys.argv[1:] or [k for k in DOSE if (S / "gates" / k / "readable.json").exists()]
    parts = json.loads((D / "causal" / "stage278" / "effect.json").read_text())["parts"]
    main_e = {"burden": parts["burden"]["E"], "sulcal": parts["sulcal"]["E"]}
    s1 = json.loads((D / "causal" / "stage279" / "gates" / "s1" / "effect.json").read_text())["parts"]["sulcal"]["E"]
    log = S / "gates" / "b0.log"
    b0_ok = b0(log.read_text()) if log.exists() else False
    report = {}
    for letter in letters:
        meta = json.loads((D / f"bank_causal_nofield_fixedpos_s295{letter}" / "bank279.json").read_text())
        effect = json.loads((S / "gates" / letter / "effect.json").read_text())
        readable = json.loads((S / "gates" / letter / "readable.json").read_text())
        report[letter] = bank_gates(letter, meta, effect, readable, main_e, s1)
    finish(report, b0_ok)
    text = "\n".join(show(letter, report[letter], main_e, s1) for letter in report)
    (S / "gates.json").write_text(json.dumps(report, indent=1) + "\n")
    (S / "gates.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
