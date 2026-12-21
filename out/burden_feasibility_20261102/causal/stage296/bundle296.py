"""Stage 296's bundle: stage 277's bundle277.py, unchanged, with the spot as the bank's eighth factor.

    python causal/stage296/bundle296.py RUN OUT.npz [--untrained]        (bundle277.py's own arguments)

bundle277.py writes the factors causal_bundle.py takes from bank.CAUSAL_FACTORS; this sets them to stage 283's
spot.FACTORS8 (column 3, a factor with no parents, so its own part is the factor itself), as stage 283's
bundle283.py does for the recipe's runs, and runs it. Run from the repo root with causal/stage267 first on
PYTHONPATH (warm is stage 267's copy), then the stage root, the shim and the repo root.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "stage283"), str(HERE.parent / "stage277")]
import spot as S  # noqa: E402  (stage 283; it puts the stage root first on the path)

sys.path.insert(0, str(HERE.parent / "stage267"))  # so `warm` is stage 267's copy again, as bundle277.py checks

if __name__ == "__main__":
    S.B.CAUSAL_FACTORS = dict(S.FACTORS8)
    import bundle277  # noqa: E402  (stage 277)
    import causal_bundle  # noqa: E402

    if causal_bundle.B is not S.B or list(causal_bundle.B.CAUSAL_FACTORS.values())[3] != "spot":
        raise SystemExit("causal_bundle does not see stage 283's eight factors")
    bundle277.main()
