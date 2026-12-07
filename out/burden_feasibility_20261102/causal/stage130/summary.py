"""Stage 130's reading, step 1 (rules in HANDOFF section 6, written 4 Dec about 16:12, before any result): rule R,
the gate for training at 2 mm, on the whole image's linear readout (held-out same-visit subjects), then every target and
readout described.

    python summary.py CHECK_JSON
"""

import json
import sys
from pathlib import Path

VIEWS = ("T1", "FLAIR")
RULED = ("thickness", "hippocampus")  # adjusted for icv
ORDER = ("icv", "brain", "ventricle", "hippocampus", "thickness", "wmh", "asymmetry")
READOUTS = (("voxels_linear", "whole image, linear (the rule's)"), ("pca_linear", "64 PCA scores, ridge"),
            ("pca_kernel", "64 PCA scores, kernel"))


def gain(cell):
    return cell["diff"] >= 0.05 and cell["lo"] > 0


def rule_r(cells):
    """cells: target -> view -> {'diff', 'lo', ...} for the two ruled targets."""
    if any(all(gain(cells[t][v]) for v in VIEWS) for t in RULED):
        return "gain: the 2 mm image carries more of the fine anatomy; step 2 (training at 2 mm) is proposed"
    if all(cells[t][v]["diff"] < 0.02 for t in RULED for v in VIEWS):
        return "no gain: step 2 is not proposed"
    return "unresolved: step 2 is the user's call"


def read(path):
    report = json.loads(Path(path).read_text())
    res = report["results"]
    lines = ["== Stage 130, step 1: does the 2 mm ADNI image carry FreeSurfer anatomy the 3 mm image does not?",
             "   held-out same-visit subjects; R² 3 mm → 2 mm (difference, 95% interval); T1 | FLAIR",
             "   banks: " + "; ".join(f"{k} {v['shape']} with {v['mask_voxels']} brain voxels"
                                      for k, v in report["banks"].items())]
    voxels = res["voxels_linear"]
    cells = {t: {v: voxels[v][t] for v in VIEWS} for t in RULED}
    lines.append("\n-- Rule R (whole image, linear), adjusted for icv:")
    for t in RULED:
        lines.append(f"  {t:12s} " + " | ".join(
            f"{c['3mm']:+.2f} → {c['2mm']:+.2f} ({c['diff']:+.3f}, {c['lo']:+.3f} to {c['hi']:+.3f})"
            for c in (cells[t][v] for v in VIEWS)))
    result = {"R": rule_r(cells)}
    lines.append(f"rule R: {result['R']}")
    for readout, name in READOUTS:
        if readout not in res:
            continue
        lines.append(f"\n-- Described: {name}")
        for target in ORDER + tuple(f"raw:{t}" for t in ORDER[1:]):
            if target not in res[readout]["T1"]:
                continue
            row = " | ".join(f"{c['3mm']:+.2f} → {c['2mm']:+.2f} ({c['diff']:+.3f}, {c['lo']:+.3f} to {c['hi']:+.3f})"
                             for c in (res[readout][v][target] for v in VIEWS))
            n = report["subjects"].get(target, {})
            lines.append(f"  {target:16s} {row}   [{n.get('train', '?')} + {n.get('heldout', '?')}]")
    if "pca_error" in report:
        lines.append(f"\n  the 64 PCA scores' readouts failed: {report['pca_error']}")
    return result, "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(read(sys.argv[1])[1], end="")
