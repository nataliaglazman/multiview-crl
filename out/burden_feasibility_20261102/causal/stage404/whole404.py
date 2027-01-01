"""Stage 404 (rules: causal/stage404/RULES.md): stage 333's whole333.py train, with this stage's trainer copy (--batch-size, --tau) in place of stage 301's.
This folder first on PYTHONPATH, then stages 333 and 305.   python whole404.py train BANK RUN cold STEPS EVERY ...
"""
import sys

import whole333

whole333.TRAINER_SHA = "0b6b681387e7"  # this stage's warm.py

if __name__ == "__main__":
    if sys.argv[1] != "train":
        raise SystemExit("REFUSED: only train")
    sys.exit(whole333.train(sys.argv[2:]))
