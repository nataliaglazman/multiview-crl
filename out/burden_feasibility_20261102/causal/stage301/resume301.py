"""Stage 301's helper for run_resumable.sh (rules in causal/stage301/NOTES.md).

  python resume301.py step RUN       print the step of RUN/resume.pt (exit 1 if it is missing or unreadable)
  python resume301.py cut LOG STEP   keep LOG's lines up to the first "step N" line with N > STEP; drop the rest

The cut drops NUL bytes (logs on NFS have held them after a pod moved) before it looks for step lines. When the last
step line it keeps is below the last loss line the trainer prints at or before STEP (every 50 steps; the step-0
evaluation line counts), lines were lost when the job stopped, and the kept log ends with one line that says so
(amendment 2 in NOTES.md).
"""

import os
import re
import sys
from pathlib import Path

STEP_LINE = re.compile(r"step +(\d+)\b")
LOSS_EVERY = 50  # warm.py prints its loss line when step % 50 == 0


def saved_step(run):
    import torch

    try:
        state = torch.load(Path(run) / "resume.pt", map_location="cpu", weights_only=False)
        return int(state["step"])
    except Exception as error:  # a missing, partial or foreign file is not resumable
        print(f"no usable resume.pt in {run}: {error}", file=sys.stderr)
        return None


def cut(log, step):
    text = Path(log).read_text(errors="replace")
    nuls = text.count("\x00")
    lines = text.replace("\x00", "").splitlines(keepends=True)
    kept, last = [], None
    for line in lines:
        match = STEP_LINE.match(line)
        if match:
            if int(match.group(1)) > step:
                break
            last = int(match.group(1))
        kept.append(line)
    if kept and not kept[-1].endswith("\n"):
        kept[-1] += "\n"
    gap = last is None or last < LOSS_EVERY * (step // LOSS_EVERY)
    if gap:
        lost = "the log held no step line" if last is None else f"log lines after step {last} were lost"
        kept.append(f"{lost} when the job stopped; training continues from the save at step {step}\n")
    part = Path(str(log) + ".part")
    part.write_text("".join(kept))
    os.replace(part, log)
    return len(kept) - gap, len(lines) - (len(kept) - gap), last, nuls, gap


def main(argv):
    if len(argv) == 2 and argv[0] == "step":
        step = saved_step(argv[1])
        if step is None:
            return 1
        print(step)
        return 0
    if len(argv) == 3 and argv[0] == "cut":
        kept, dropped, last, nuls, gap = cut(argv[1], int(argv[2]))
        note = f"{argv[1]}: kept {kept} lines up to the save at step {argv[2]} (last step line kept: {last}), dropped {dropped}"
        if nuls:
            note += f"; removed {nuls} NUL bytes"
        if gap:
            note += "; lines after that step line were lost when the job stopped (a line in the log says so)"
        print(note)
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
