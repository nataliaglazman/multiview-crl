"""Stage 353 (rules: causal/stage353/NOTES.md): stage 333's whole333.py train, with this stage's trainer copy (--lr) in place of stage 301's.
This folder first on PYTHONPATH, then stages 333 and 305.   python whole353.py train BANK RUN cold STEPS EVERY ...
"""
import sys

import whole333

whole333.TRAINER_SHA = "87efbcb4e239"  # this stage's warm.py

if __name__ == "__main__":
    if sys.argv[1] != "train":
        raise SystemExit("REFUSED: only train")
    sys.exit(whole333.train(sys.argv[2:]))
