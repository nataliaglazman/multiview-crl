"""Stage 301's helper for run_resumable.sh (rules in causal/stage301/NOTES.md).

  python resume301.py step RUN       print the step of RUN/resume.pt (exit 1 if it is missing or unreadable)
  python resume301.py cut LOG STEP   keep LOG's lines up to the first "step N" line with N > STEP; drop the rest
"""

import os
import re
import sys
from pathlib import Path

STEP_LINE = re.compile(r"step +(\d+)\b")


def saved_step(run):
    import torch

    try:
        state = torch.load(Path(run) / "resume.pt", map_location="cpu", weights_only=False)
        return int(state["step"])
    except Exception as error:  # a missing, partial or foreign file is not resumable
        print(f"no usable resume.pt in {run}: {error}", file=sys.stderr)
        return None


def cut(log, step):
    lines = Path(log).read_text(errors="replace").splitlines(keepends=True)
    kept = []
    for line in lines:
        match = STEP_LINE.match(line)
        if match and int(match.group(1)) > step:
            break
        kept.append(line)
    if kept and not kept[-1].endswith("\n"):
        kept[-1] += "\n"
    part = Path(str(log) + ".part")
    part.write_text("".join(kept))
    os.replace(part, log)
    return len(kept), len(lines) - len(kept)


def main(argv):
    if len(argv) == 2 and argv[0] == "step":
        step = saved_step(argv[1])
        if step is None:
            return 1
        print(step)
        return 0
    if len(argv) == 3 and argv[0] == "cut":
        kept, dropped = cut(argv[1], int(argv[2]))
        print(f"{argv[1]}: kept {kept} lines up to step {argv[2]}, dropped {dropped}")
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
