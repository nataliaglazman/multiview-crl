"""Stage 259: joins the interim scorings of single block ends (interim/toEEEk/a.json and detect.json) into
interim/a.json and interim/detect.json, which summary.py reads. Described only; rule R259 is read at 200,000 steps.

    python causal/stage259/interim_join.py causal/stage259/interim

Every call holds the 20 baseline codes (the reference and stage 250's). A code's reading does not depend on the other
codes in its call (18 Dec: the 20 baseline codes read the same to the last digit in a 20-code and a 30-code call), so
joining single ends gives what one call on all of them would. This is checked again here: a code that is in two calls
must have the same verdict and the same numbers within 1e-9 in both, or nothing is written. Prints which codes are
complete and which hold at the newest end and at the end before, and writes interim/changed.txt (changed or same).
"""

import json
import sys
from pathlib import Path

SEEDS = range(6, 16)


def numbers(x):
    if isinstance(x, dict):
        return [v for k in sorted(x) if k != "path" for v in numbers(x[k])]
    if isinstance(x, (list, tuple)):
        return [v for y in x for v in numbers(y)]
    return [float(x)] if isinstance(x, (bool, int, float)) else []


def same(a, b):
    x, y = numbers(a), numbers(b)
    return len(x) == len(y) and all(abs(p - q) <= 1e-9 for p, q in zip(x, y))


def join(folder):
    """(kernel, detect, ends) from the single-end folders, or exits when two calls disagree on a code."""
    parts = sorted(p for p in Path(folder).glob("to[0-9][0-9][0-9]k") if (p / "a.json").exists() and (p / "detect.json").exists())
    if not parts:
        sys.exit(f"no scored block end in {folder}")
    kernel, detect = {}, None
    for part in parts:
        a, d = json.loads((part / "a.json").read_text()), json.loads((part / "detect.json").read_text())
        if detect is None:
            detect = {**d, "rows": {}}
        for store, new, what in ((kernel, a, "kernel"), (detect["rows"], d["rows"], "linear")):
            for name, value in new.items():
                if name in store and not same(store[name], value):
                    sys.exit(f"{name} ({what}) reads differently in {part.name} than in an earlier call: not joined")
                store[name] = value
    return kernel, detect, [int(p.name[2:5]) for p in parts]


def main(folder):
    folder = Path(folder)
    kernel, detect, ends = join(folder)
    (folder / "a.json").write_text(json.dumps(kernel, indent=1))
    (folder / "detect.json").write_text(json.dumps(detect, indent=1))
    sets = {
        end: (
            {s for s in SEEDS if kernel[f"at{end:03d}k_s{s}"]["holds_kernel"]},
            {s for s in SEEDS if detect["rows"][f"at{end:03d}k_s{s}"]["holds"]},
        )
        for end in [20, *ends]
    }
    new, old = ends[-1], ([20, *ends])[-2]
    for end in (old, new):
        print(f"at {end},000 steps: complete {len(sets[end][0])} of 10 {sorted(sets[end][0])}, holds {len(sets[end][1])} of 10 {sorted(sets[end][1])}")
    changed = sets[new] != sets[old]
    (folder / "changed.txt").write_text("changed\n" if changed else "same\n")
    print(f"joined {len(ends)} block end(s): {', '.join(str(e) for e in ends)} (thousand steps); against the end before: {'changed' if changed else 'the same codes'}")


if __name__ == "__main__":
    main(sys.argv[1])
