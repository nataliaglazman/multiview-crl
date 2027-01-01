"""Stage 442 (rules: causal/stage442/RULES.md): stage 333's whole333.py train, with this stage's trainer copy (--continue-from, --scanner-batches, --move, --look, --same-code) in place of stage 301's.
This folder first on PYTHONPATH, then stages 333 and 305.   python whole442.py train BANK RUN cold STEPS EVERY ...
"""
import sys

import whole333

whole333.TRAINER_SHA = "6988f8870e1b"  # this stage's warm.py

if __name__ == "__main__":
    if sys.argv[1] != "train":
        raise SystemExit("REFUSED: only train")
    sys.exit(whole333.train(sys.argv[2:]))
