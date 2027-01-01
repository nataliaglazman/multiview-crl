"""Stage 326, described only (no rule reads it): what else does each region learn while the spot is learned or not? Every feature's own part by training
step (the official reader, read326.py; lower of T1 and FLAIR), both kinds of batches, in g09 and in g01 alone (scans at 40%, seeds 6-10) and in stage
302's cube (full-strength scans; its networks read by course326.py on a scratch copy of the test scans: course/cube.json, course/cube_alike.json).

    PYTHONPATH=. python out/burden_feasibility_20261102/causal/stage326/features326.py      (from the repository root)
        -> course/features.json (kept reads are not read again), course/features.txt"""

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorelong326 as L  # noqa: E402

TAG, STEPS, C = "s326a40", (0, 10000, 20000, 30000, 40000, 50000), L.HERE / "course"
NAMES = "brain ventricle burden spot thickness temporal lr sulcal".split()


def line(label, rows):
    """rows: one list of eight lower-view reads per code."""
    cells = (f"{n} {statistics.median(r[i] for r in rows):5.2f} ({sum(r[i] >= L.R.HOLD for r in rows)})" for i, n in enumerate(NAMES))
    return f"  {label:32s}" + "  ".join(cells)


def main():
    names, own, _ = L.Q.people(L.D / f"bank_causal_nofield_fixedpos_{TAG}")
    assert names == NAMES
    want = {f"{g} {kind} s{s} @{k}": ([L.run_name(f"{TAG}_{g}", kind, 8, s)], k, [8]) for g in ("g09", "g01") for kind in L.R.KINDS for k in STEPS for s in L.FIVE}
    reads = L.Q.read_all(want, L.Codes(L.HERE / "bundles", own, names), own, C / "features.json")
    out = ["Own part of every feature by training step (R2, lower of T1 and FLAIR): median, and in brackets how many codes hold it (.40 or more).",
           "g09 and g01: five codes each, scans at 40%. The cube of stage 302: full-strength scans, ten codes with random batches, five with look-alikes."]
    for g in ("g09", "g01"):
        for kind in L.R.KINDS:
            out += [line(f"{g}, {kind}, step {k:,}", [[min(v) for v in zip(*reads[f"{g} {kind} s{s} @{k}"])] for s in L.FIVE]) for k in STEPS]
    for kind, name in (("alike", "cube_alike.json"), ("random", "cube.json")):
        cube = json.loads((C / name).read_text()) if (C / name).exists() else {}
        for k in (4000, 8000, 12000, 16000, 20000):
            rows = [[min(v[n]) for n in NAMES] for key, v in cube.items() if key.endswith(f" {k}")]
            out += [line(f"cube, {kind}, step {k:,}", rows)] if rows else []
    (C / "features.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
