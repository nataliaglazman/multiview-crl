"""sim402.py's "all" version with difficulties taken away again (EXTRA2.md). Described only.  python sim402c.py run OUT ..."""

import sim402 as S

REST = dict(displaced=3, extra=40, **S.PASSES)
S.VARIANTS = S.VARIANTS | dict(
    fix_pair=dict(moves=3.0, **REST),
    fix_pair_moves=dict(REST),
    fix_moves=dict(pair=True, **REST),
    fix_people=dict(moves=3.0, pair=True, extra=40, **S.PASSES),
    fix_pair_people=dict(moves=3.0, extra=40, **S.PASSES),
)

if __name__ == "__main__":
    S.main()
