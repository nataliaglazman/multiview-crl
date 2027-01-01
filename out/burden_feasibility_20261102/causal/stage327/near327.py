"""Stage 327 (rules: causal/stage327/NOTES.md): the 2 mm two-visit bank of the people stage 319 did not use, because all
their other visits are less than 2 years from the first. Stage 319's visits319.py does all the work, unchanged; only the
list of people differs (each person's furthest other visit). Neither of stage 319's arms trained on any of them.

  python near327.py list                               counts only
  python near327.py build OUT [--workers 8]            resumable
  python near327.py check OUT                          stage 319's checks; writes alignment.npy and keep.npy
"""

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "stage319"), str(HERE.parent / "stage187"), str(ROOT)]

import visits319 as V  # noqa: E402

FAR = Path("/data/natalia/longitudinal/bank2v_n4_96/people.csv")  # stage 319's people
YEARS = V.YEARS
everyone = V.people


def people(with_freesurfer=True):
    """visits319.people() for any gap, without stage 319's people and without gaps of 2 years or more."""
    V.YEARS = 0.0
    rows, _ = everyone(with_freesurfer)
    with open(FAR, newline="") as f:
        far = {r["subject"] for r in csv.DictReader(f)}
    rows = [r for r in rows if r["subject"] not in far and abs(float(r["gap_years"])) < YEARS]
    known = [r for r in rows if r["scanner1"] and r["scanner2"]]
    counts = {"people": len(rows), "later visit is the second one": sum(float(r["gap_years"]) > 0 for r in rows),
              "scanner known at both visits": len(known),
              "same scanner model at both visits": sum(r["scanner1"] == r["scanner2"] for r in known)}
    if with_freesurfer:
        counts["FreeSurfer at both visits"] = sum(bool(r["fs_uid1"] and r["fs_uid2"]) for r in rows)
    return rows, counts


def main():
    V.people = people
    status = V.main()
    if sys.argv[1] == "build":
        note = Path(sys.argv[2]) / "bank.json"
        note.write_text(json.dumps({**json.loads(note.read_text()), "stage": 327, "years": f"under {YEARS}"}, indent=1))
    return status


if __name__ == "__main__":
    sys.exit(main())
