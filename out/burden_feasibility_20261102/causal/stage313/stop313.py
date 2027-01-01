"""Stage 313: the checkpoint a run is read at (stage 267's rule; rules in causal/stage313/NOTES.md).

  python stop313.py REPORT.json contrastive|rebuild [LAST [EVERY]]     prints the step

Among the checkpoints (EVERY, 2 EVERY, ..., LAST) the one with the lowest held-out loss on the validation people, the
earlier on a tie. contrastive: the trainer's held-out InfoNCE (heldout.heldout_loss, what stage 290 read).
rebuild: its held-out rebuilding loss (heldout_recon). The curve must hold every evaluation from 0 to LAST, all finite.
"""
import json
import math
import sys
from pathlib import Path


def curve(report, kind):
    rows = json.loads(Path(report).read_text())["history"]
    read = {"contrastive": lambda r: r["heldout"]["heldout_loss"], "rebuild": lambda r: r["heldout_recon"]}[kind]
    return {int(r["step"]): float(read(r)) for r in rows}


def stop(values, last=20000, every=2000):
    wanted = list(range(0, last + 1, every))
    if sorted(values) != wanted or not all(math.isfinite(v) for v in values.values()):
        raise SystemExit(f"the curve holds steps {sorted(values)}, not {wanted}, or a value is not finite")
    return min((values[s], s) for s in wanted[1:])[1]


if __name__ == "__main__":
    print(stop(curve(sys.argv[1], sys.argv[2]), *(int(x) for x in sys.argv[3:5])))
