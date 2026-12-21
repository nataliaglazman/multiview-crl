"""Does the full read (run/reads.json) reproduce the early read (run/reads_early.json) for every code both hold?

Compares each view's stage 96 values (linear, kernel), each own part's R2, and the completeness verdicts.
    python causal/stage286/check_early.py [EARLY.json] [FULL.json]
"""
import json
import sys
from pathlib import Path

S = Path(__file__).resolve().parent


def leaves(entry):
    for view in ("T1", "FLAIR"):
        for kind in ("linear", "kernel"):
            for i, v in enumerate(entry[view][kind]):
                yield f"{view} {kind}[{i}]", v
        for part, v in entry[view]["own_r2"].items():
            yield f"{view} own {part}", v


def main(early_path=S / "run/reads_early.json", full_path=S / "run/reads.json"):
    early, full = json.loads(Path(early_path).read_text()), json.loads(Path(full_path).read_text())
    shared = [k for k in early if k in full]
    missing = [k for k in early if k not in full]
    worst, verdicts = 0.0, []
    for k in shared:
        a, b = dict(leaves(early[k])), dict(leaves(full[k]))
        assert a.keys() == b.keys(), k
        worst = max(worst, max(abs(a[x] - b[x]) for x in a))
        verdicts += [k for v in ("complete_linear", "complete_kernel") if early[k][v] != full[k][v]]
    print(f"codes in both: {len(shared)}; early codes missing from the full read: {missing or 'none'}")
    print(f"largest difference: {worst:.2e}; verdicts that differ: {verdicts or 'none'}")
    ok = not missing and not verdicts and worst < 1e-9
    print("the full read reproduces the early read" if ok else "THE FULL READ DOES NOT REPRODUCE THE EARLY READ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
