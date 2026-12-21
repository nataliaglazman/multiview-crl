"""Stage 283: gates K1-K3 for each built bank, read from gates283.sh's outputs (rules in causal/stage283/NOTES.md).

    python causal/stage283/gates283.py [LETTER ...]        writes causal/stage283/gates.json and gates.txt

A letter may carry a suffix (l_g029): the gate outputs of a bank that was built again are kept under that name.
"""

import json
import sys
from pathlib import Path

S = Path(__file__).resolve().parent
D = S.parents[1]
DESIGNED = {"h": "above", "l": "below"}
BELOW, EQUAL, BURDEN_WITHIN, OTHERS_E, READ, FAR = 0.5, 2.0, 0.05, 10.0, 0.52, 6.0
VIEWS = ("T1", "FLAIR")
BANK_VIEWS = ("t1_04", "flair")


def bank_gates(letter, meta, effect, readable, main_burden, raised=False):
    """The three gates of one bank from its build record, its image effects and its positive control. ``raised``:
    L's gain was raised after it failed K3, so its class is the one measured (anything but above)."""
    against = meta["against_main_bank"]
    redrawn = sum(count for count, _ in meta["redrawn_against_main_bank"].values())
    built = {split: cell["subjects"] for split, cell in against.items()}
    records = sorted({key for cell in against.values() for key in cell["records_differ"]})
    farthest = max(cell[view]["farthest_from_centre"] for cell in against.values() for view in BANK_VIEWS)
    unchanged = sum(cell[view]["unchanged_subjects"] for cell in against.values() for view in BANK_VIEWS)
    whole = built == dict(zip(("train", "val", "test"), meta["sizes"]))
    parts = effect["parts"]
    rho = parts["spot"]["E"] / parts["burden"]["E"]
    measured = "below" if rho <= BELOW else "equal" if rho <= EQUAL else "above"
    class_ok = measured != "above" if (raised and letter == "l") else measured == DESIGNED[letter]
    burden_same = abs(parts["burden"]["E"] / main_burden - 1) <= BURDEN_WITHIN
    others = min(parts[o]["E"] for o in parts if o not in ("spot", "burden"))
    names = readable["names"]
    read = {name: readable["lower_view"][names.index(name)] for name in ("spot", "burden")}
    row = {
        "gain": meta["spot"]["gain"], "radius": meta["spot"]["radius"], "raised": raised,
        "K1": bool(whole and redrawn == 0 and not records and farthest < FAR), "whole_bank": whole,
        "redrawn": redrawn, "records_differ": records, "farthest_changed_voxel": farthest,
        "views_without_a_change": unchanged,
        "K2": bool(class_ok and burden_same and others >= OTHERS_E), "class": measured,
        "designed_class": DESIGNED[letter], "rho": rho, "burden_E_against_main": parts["burden"]["E"] / main_burden,
        "smallest_other_E": others, "E": {name: [parts[name][v]["E"] for v in VIEWS] for name in parts},
        "K3": bool(read["spot"] >= READ and read["burden"] >= READ), "read_lower_view": read,
        "read": dict(zip(names, zip(*(readable["views"][v]["r2"] for v in VIEWS)))),
    }
    row["passes"] = row["K1"] and row["K2"] and row["K3"]
    return row


def show(letter, row):
    yes = lambda flag: "passes" if flag else "FAILS"  # noqa: E731
    return "\n".join([
        f"bank {letter.upper()} (spot gain {row['gain']:g}, radius {row['radius']:g}): {yes(row['passes'])}",
        f"  K1 {yes(row['K1'])}: {'the whole bank' if row['whole_bank'] else 'NOT the whole bank'}; redrawn subjects "
        f"{row['redrawn']}; records that differ from the main bank's: {row['records_differ'] or 'none'}; farthest changed "
        f"voxel {row['farthest_changed_voxel']:.1f} from its subject's centre of change (bar {FAR:g}); "
        f"{row['views_without_a_change']} subject-views unchanged",
        f"  K2 {yes(row['K2'])}: the spot's E is {row['rho']:.2f} of burden's: {row['class']} (designed "
        f"{row['designed_class']}{', gain raised' if row['raised'] else ''}); burden's E is "
        f"{row['burden_E_against_main']:.2f} of the main bank's; smallest other part {row['smallest_other_E']:.1f}",
        "     E (T1 / FLAIR): " + ", ".join(f"{n} {a:.2f} / {b:.2f}" for n, (a, b) in
                                            sorted(row["E"].items(), key=lambda kv: min(kv[1]))),
        f"  K3 {yes(row['K3'])}: read from the scans in the lower view: spot {row['read_lower_view']['spot']:.2f}, "
        f"burden {row['read_lower_view']['burden']:.2f} (bar {READ})",
        "     read (T1 / FLAIR): " + ", ".join(f"{n} {a:.2f} / {b:.2f}" for n, (a, b) in row["read"].items())])


def main():
    letters = sys.argv[1:] or [d.name for d in sorted((S / "gates").iterdir()) if (d / "readable.json").exists()]
    main_burden = json.loads((D / "causal" / "stage278" / "effect.json").read_text())["parts"]["burden"]["E"]
    report, text = {}, []
    for name in letters:
        letter = name.split("_")[0]
        record = D / f"bank_causal_nofield_fixedpos_s283{letter}" / "bank283.json"
        kept = S / "gates" / name / "bank283.json"  # a dropped or rebuilt bank's build record is kept here
        meta = json.loads((kept if kept.exists() else record).read_text())
        effect = json.loads((S / "gates" / name / "effect.json").read_text())
        readable = json.loads((S / "gates" / name / "readable.json").read_text())
        raised = (S / "gates" / name / "RAISED").exists()
        report[name] = bank_gates(letter, meta, effect, readable, main_burden, raised)
        text.append(show(name, report[name]))
    (S / "gates.json").write_text(json.dumps(report, indent=1) + "\n")
    (S / "gates.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
