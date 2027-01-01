"""Stage 382 (rules: NOTES.md): stage 333's whole-scan launcher with this stage's trainer copy.   python whole382.py train BANK RUN cold STEPS EVERY ...   (stage382 first on PYTHONPATH, then stage 333, stage 305)"""
import sys

import whole333

whole333.TRAINER_SHA = "7bbb6fd0169d"  # this stage's warm.py

if __name__ == "__main__":
    if sys.argv[1] != "train":
        raise SystemExit("REFUSED: only train")
    sys.exit(whole333.train(sys.argv[2:]))
