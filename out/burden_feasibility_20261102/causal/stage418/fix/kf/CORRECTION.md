# Correction of one check in RULES_K.md's and RULES_LOCAL.md's jobs

Written 29 December 2026 after RULES_K.md's job stopped at its check and before any result of either job was read. Sent only after a yes.

**The check:** "stage 415's codes give stage 415's own readings within .0001 and its bias within .0005". The readings agree (5e-15); the bias does not (.152).
**Why:** stage 415 computed that bias from T1 alone. Its blocks are called me42, me1 and me2, and `read384.joined` takes one scan type for "both scans" when a block's name begins with m. Shown: the readings saved inside stage 415's
bias files equal this stage's T1-alone readings of the same networks within 4e-15, and differ from the both-scans readings by up to .22.
**Corrected check:** this stage's bias of the same three networks **from T1 alone** equals stage 415's within the same .0005. Limit, sets, questions, lines and words stay as frozen. One line changes in `real_k418.py` and in `local418.py`; `t1bias418.py` computes the three pieces.
The sets' own bias stays what it was: both scans, blocks whose names do not begin with m.
