"""Stage 283: causal_bundle.py, unchanged, with the spot as the bank's eighth factor.

    python causal/stage283/bundle283.py RUN OUT.npz        (causal_bundle.py's own arguments)

causal_bundle.py takes the factors' columns and names from bank.CAUSAL_FACTORS; this sets them to spot.FACTORS8
(column 3, a factor with no parents, so its own part is the factor itself) and runs it.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import spot as S  # noqa: E402

if __name__ == "__main__":
    S.B.CAUSAL_FACTORS = dict(S.FACTORS8)
    import causal_bundle

    causal_bundle.main()
