"""Stage 301's comparison of two finished test runs (rules in causal/stage301/NOTES.md).

  python compare301.py RUN_A LOG_A RUN_B LOG_B

Same files: every checkpoint (*.pt but resume.pt) in both folders, each tensor equal (dtype, shape, values) and each
other value equal; report.json equal but for its "args"; the logs' step lines equal once the seconds-per-step figure
is removed. Prints one line per item and SAME or DIFFERENT; exit 0 only when everything is the same.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

import torch

STEP_LINE = re.compile(r"step +\d+\b")
TIMING = re.compile(r" ?\d+\.\d+s/step")


def differences(a, b, where=""):
    if torch.is_tensor(a) or torch.is_tensor(b):
        if not (torch.is_tensor(a) and torch.is_tensor(b)):
            return [f"{where}: tensor against {type(b if torch.is_tensor(a) else a).__name__}"]
        if a.dtype != b.dtype or a.shape != b.shape:
            return [f"{where}: {a.dtype} {tuple(a.shape)} against {b.dtype} {tuple(b.shape)}"]
        if not torch.equal(a, b):
            gap = (a.double() - b.double()).abs().max().item() if a.is_floating_point() else "integers differ"
            return [f"{where}: values differ (largest gap {gap})"]
        return []
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [f"{where}: keys {sorted(map(str, set(a) ^ set(b)))} in one only"]
        return [d for k in a for d in differences(a[k], b[k], f"{where}/{k}")]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f"{where}: length {len(a)} against {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f"{where}[{i}]")]
    if isinstance(a, float) and isinstance(b, float) and a != a and b != b:  # NaN in both
        return []
    return [] if a == b else [f"{where}: {a!r} against {b!r}"]


def step_lines(log):
    return [TIMING.sub("", line) for line in Path(log).read_text(errors="replace").splitlines() if STEP_LINE.match(line)]


def main(run_a, log_a, run_b, log_b):
    run_a, run_b = Path(run_a), Path(run_b)
    same = True
    names_a = sorted(p.name for p in run_a.glob("*.pt") if p.name != "resume.pt")
    names_b = sorted(p.name for p in run_b.glob("*.pt") if p.name != "resume.pt")
    if names_a != names_b:
        print("checkpoints: DIFFERENT names", names_a, names_b)
        same = False
    for name in sorted(set(names_a) & set(names_b)):
        found = differences(
            torch.load(run_a / name, map_location="cpu", weights_only=False),
            torch.load(run_b / name, map_location="cpu", weights_only=False),
        )
        raw = hashlib.sha256((run_a / name).read_bytes()).digest() == hashlib.sha256((run_b / name).read_bytes()).digest()
        print(f"{name}: {'SAME' if not found else 'DIFFERENT'} (file bytes {'equal' if raw else 'differ'})")
        for line in found[:8]:
            print("   ", line)
        same &= not found
    report_a = json.loads((run_a / "report.json").read_text())
    report_b = json.loads((run_b / "report.json").read_text())
    for report in (report_a, report_b):
        report.pop("args", None)
    found = differences(report_a, report_b)
    rows = len(report_a.get("history", []))
    print(f"report.json ({rows} evaluation rows): {'SAME' if not found else 'DIFFERENT'}")
    for line in found[:8]:
        print("   ", line)
    same &= not found
    lines_a, lines_b = step_lines(log_a), step_lines(log_b)
    differ = [i for i, (x, y) in enumerate(zip(lines_a, lines_b)) if x != y]
    log_same = len(lines_a) == len(lines_b) and not differ
    print(f"log step lines ({len(lines_a)} and {len(lines_b)}): {'SAME' if log_same else 'DIFFERENT'}")
    for i in differ[:4]:
        print("    A:", lines_a[i][:160])
        print("    B:", lines_b[i][:160])
    same &= log_same
    print("ALL SAME" if same else "DIFFERENT")
    return 0 if same else 1


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
