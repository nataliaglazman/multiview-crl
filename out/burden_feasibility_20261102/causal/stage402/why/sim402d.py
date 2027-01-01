"""sim402.py's base with long training and random moves of different size (EXTRA3.md). Described only."""

import sim402 as S

S.VARIANTS = S.VARIANTS | dict(
    still_long=dict(steps=20000),
    moves15_long=dict(moves=1.5, steps=20000),
    moves3_long=dict(moves=3.0, steps=20000),
)

if __name__ == "__main__":
    S.main()
