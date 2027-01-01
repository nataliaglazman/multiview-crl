"""Stage 450 (rules: causal/stage450/RULES.md): stage 333's whole333.py train, with this stage's trainer copy (--match-head) in place of stage 301's.
This folder first on PYTHONPATH, then stages 333 and 305.   python whole450.py train BANK RUN cold STEPS EVERY ...
"""
import sys

import whole333

whole333.TRAINER_SHA = "a23b0356f05f"  # this stage's warm.py

if __name__ == "__main__":
    if sys.argv[1] != "train":
        raise SystemExit("REFUSED: only train")
    sys.exit(whole333.train(sys.argv[2:]))
