"""Stage 283, gate K3: stage 279's positive control (readable.py, unchanged) with the spot among the own parts.

    python causal/stage283/readable283.py BANK OUT.json [--t1key t1_04] [--threads 6]
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[0] / "stage279")]
import readable  # noqa: E402  (stage 279)
import spot as S  # noqa: E402

if __name__ == "__main__":
    S.B.CAUSAL_FACTORS = dict(S.FACTORS8)  # readable.own_parts and causal_bundle.own_noise read the names there
    readable.main()
