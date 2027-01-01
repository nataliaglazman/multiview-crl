"""sim402e.py with T1 and FLAIR lined up again (EXTRA5.md). Described only.  python sim402f.py run OUT --variants big_fix_pair"""

import sim402 as S
import sim402e  # noqa: F401  its patches and its ``one``

S.VARIANTS = S.VARIANTS | dict(big_fix_pair=dict(moves=3.0, displaced=3, extra=40, patches=(3, 6), **S.PASSES))

if __name__ == "__main__":
    S.main()
