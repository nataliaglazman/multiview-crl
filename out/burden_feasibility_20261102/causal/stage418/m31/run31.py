"""Stage 418, attempt 31a (rules: ../RULES_attempt31.md): attempt 26's M-own, but each code must say its scan's local detail AS IT IS, before the training's random move.
  python run31.py own TARGETS BANK RUN cold STEPS EVERY ...      attempt 26's run26.py with two things changed: the target, and the second task's error at every save"""
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
sys.path.insert(1, str(H.parent / "m26"))
import local415  # noqa: E402
import run26  # noqa: E402
import still31  # noqa: E402
import warm  # noqa: E402


def main(kind, targets, *arguments):
    bank, run, every, last = arguments[0], arguments[1], int(arguments[4]), int(arguments[3])
    if kind != "own" or "_still31_secondown418_" not in Path(run).name:
        raise SystemExit("REFUSED: a run with another name")
    scans, begin, kept = [np.load(f"{bank}/val_{v}.npy").astype(np.float32) for v in run26.VIEWS], warm.main, []
    few = np.linspace(0, 1999, 400).astype(int) if len(np.load(f"{bank}/train_vox.npy")) == 2000 else np.arange(48)
    home = [np.load(f"{bank}/train_{v}.npy", mmap_mode="r")[few].astype(np.float32) for v in run26.VIEWS]

    def go():
        still31.keep_clean(kept)
        local415.SmallMatches = still31.still(local415.SmallMatches, kept, scans, every, last, run, home=home)
        print("attempt 31: each code says its own scan's 256 numbers AS THE SCAN IS, before the move", flush=True)
        return begin()

    warm.main = go
    return run26.train(kind, targets, *arguments)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
