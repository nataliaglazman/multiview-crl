"""Stage 416: stage 330's window330.py, unchanged, around this stage's trainer copy (trainer/warm.py) in place of stage 301's.   python region416.py train F16 gPP CUTS BANK_2MM BANK_1MM RUN cold ..."""
import hashlib
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "stage330"))
import window330 as W  # noqa: E402

WINDOW_SHA, TRAINER_SHA = "4ae52d88c660", "ef6da1720e1d"


def main():
    have = hashlib.sha256(Path(W.__file__).read_bytes()).hexdigest()[:12]
    if have != WINDOW_SHA:
        raise SystemExit(f"REFUSED: window330.py is {have}, not {WINDOW_SHA}")
    if sys.argv[1:3] != ["train", "F16"]:
        raise SystemExit("REFUSED: train, arm F16")
    W.TRAINER_SHA = TRAINER_SHA
    return W.main()


if __name__ == "__main__":
    sys.exit(main())
