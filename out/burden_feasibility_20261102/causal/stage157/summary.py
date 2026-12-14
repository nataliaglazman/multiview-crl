"""Stage 157's reading, step 1 (rules in HANDOFF section 6, written 8 Dec about 09:35, before any result): the replica
of stage 130's 2 mm side, then rule R1, the gate for steps 2 and 3 (stage 130's rule R, one step finer), on the whole
image's linear readout (held-out same-visit subjects), then every target and readout described.

    python summary.py CHECK_JSON --stage130 STAGE130_CHECK_JSON
"""

import argparse
import json
from pathlib import Path

VIEWS = ("T1", "FLAIR")
COARSE, FINE = "2mm", "1mm"
RULED = ("thickness", "hippocampus")  # adjusted for icv
ORDER = ("icv", "brain", "ventricle", "hippocampus", "thickness", "wmh", "asymmetry")
READOUTS = (("voxels_linear", "whole image, linear (the rule's)"), ("pca_linear", "64 PCA scores, ridge"),
            ("pca_kernel", "64 PCA scores, kernel"))
REPLICA = 0.005


def gain(cell):
    return cell["diff"] >= 0.05 and cell["lo"] > 0


def rule_r1(cells):
    """cells: target -> view -> {'diff', 'lo', ...} for the two ruled targets."""
    if any(all(gain(cells[t][v]) for v in VIEWS) for t in RULED):
        return "gain: the 1 mm image carries more of the fine anatomy; steps 2 and 3 are proposed"
    if all(cells[t][v]["diff"] < 0.02 for t in RULED for v in VIEWS):
        return "no gain: steps 2 and 3 are not proposed (the user can still choose them)"
    return "unresolved: steps 2 and 3 are the user's call"


def replica(ours, reference):
    """Every whole-image linear cell's 2 mm R2 against stage 130's 2 mm R2: (cells compared, cells off by > .005,
    the largest difference). A cell missing on either side counts as off."""
    ours, reference = ours["results"]["voxels_linear"], reference["results"]["voxels_linear"]
    compared, off, largest = 0, 0, 0.0
    for view in VIEWS:
        for target, cell in reference[view].items():
            compared += 1
            mine = ours.get(view, {}).get(target)
            if mine is None:
                off += 1
                continue
            d = abs(mine[COARSE] - cell["2mm"])
            largest = max(largest, d)
            off += d > REPLICA
    return compared, off, largest


def read(path, stage130):
    report = json.loads(Path(path).read_text())
    res = report["results"]
    lines = ["== Stage 157, step 1: does the 1 mm ADNI image carry FreeSurfer anatomy the 2 mm image does not?",
             "   held-out same-visit subjects; R² 2 mm → 1 mm (difference, 95% interval); T1 | FLAIR",
             "   banks: " + "; ".join(f"{k} {v['shape']} with {v['mask_voxels']} brain voxels"
                                      for k, v in report["banks"].items())]
    compared, off, largest = replica(report, json.loads(Path(stage130).read_text()))
    result = {"replica": {"compared": compared, "off": off, "largest": largest}}
    held = compared > 0 and off == 0
    lines.append(f"\n-- Replica (stage 130's 2 mm side, whole image, linear, within {REPLICA}): {compared - off} of "
                 f"{compared} cells hold, largest difference {largest:.4f}: {'holds' if held else 'FAILS'}")
    voxels = res["voxels_linear"]
    cells = {t: {v: voxels[v][t] for v in VIEWS} for t in RULED}
    lines.append("\n-- Rule R1 (whole image, linear), adjusted for icv:")
    for t in RULED:
        lines.append(f"  {t:12s} " + " | ".join(
            f"{c[COARSE]:+.2f} → {c[FINE]:+.2f} ({c['diff']:+.3f}, {c['lo']:+.3f} to {c['hi']:+.3f})"
            for c in (cells[t][v] for v in VIEWS)))
    result["R1"] = rule_r1(cells) if held else "not read: the replica fails"
    lines.append(f"rule R1: {result['R1']}")
    for readout, name in READOUTS:
        if readout not in res:
            continue
        lines.append(f"\n-- Described: {name}")
        for target in ORDER + tuple(f"raw:{t}" for t in ORDER[1:]):
            if target not in res[readout]["T1"]:
                continue
            row = " | ".join(
                f"{c[COARSE]:+.2f} → {c[FINE]:+.2f} ({c['diff']:+.3f}, {c['lo']:+.3f} to {c['hi']:+.3f})"
                for c in (res[readout][v][target] for v in VIEWS))
            n = report["subjects"].get(target, {})
            lines.append(f"  {target:16s} {row}   [{n.get('train', '?')} + {n.get('heldout', '?')}]")
    if "pca_error" in report:
        lines.append(f"\n  the 64 PCA scores' readouts failed: {report['pca_error']}")
    return result, "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("check", type=Path)
    p.add_argument("--stage130", type=Path, required=True, help="stage 130's out/check.json (the replica's reference)")
    p.add_argument("--json", type=Path, default=None, help="also write the rule's result here")
    a = p.parse_args()
    result, text = read(a.check, a.stage130)
    print(text, end="")
    if a.json:
        a.json.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
