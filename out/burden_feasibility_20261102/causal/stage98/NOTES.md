# Stage 98: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 3655–3693 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 98: hold-rule threshold sweeps on the codes already scored (no training; 30 Nov about 21:30; the user asked for it)

- **Why.** The paper's reviewer table lists the bespoke .40 threshold as a weak point. This stage shows how the
  conclusions move as the threshold moves.
- **This is a description, not a test.** The values were already read in stages 95 and 96 and earlier, so no rule
  written now could be blind. The blind version is part of stage 97 (above).
- **Codes**, both measures read both ways (stage 96's readouts):
  - stage 96's 62 codes;
  - the ten 10-unit parents of stages 82 and 85, read now the same way.
- **Thresholds:** .20 to .60 in steps of .05. A code holds at threshold t when both measures are at least t in both
  views. For each group: how many codes hold at each t, by each readout, and the band of t over which the count stays
  within one of its value at .40.
- **Files:** `causal/stage98/` (`sweep.py`, `wide.json`, `sweep.txt`).
- **Described 30 Nov 21:25 (`causal/stage98/sweep.txt`).** Codes holding at each threshold, ridge / kernel:

  | group (n) | .30 | .35 | .40 | .45 | .50 |
  |---|---|---|---|---|---|
  | 10-unit codes, main bank (10) | 9 / 9 | 9 / 9 | 9 / 9 | 9 / 9 | 9 / 9 |
  | trained at 8 units, held at .40 (8) | 8 / 8 | 8 / 8 | 8 / 8 | 8 / 8 | 7 / 8 |
  | trained at 8 units, failed at .40 (7) | 0 / 1 | 0 / 1 | 0 / 1 | 0 / 1 | 0 / 1 |
  | charts at \|C\|, main bank (9) | 9 / 9 | 8 / 9 | 7 / 9 | 6 / 9 | 3 / 9 |
  | charts at \|C\|, quarter bank (9) | 4 / 9 | 3 / 9 | 1 / 9 | 0 / 9 | 0 / 8 |
  | charts at \|C\| + 1, both banks (14) | 14 / 14 | 14 / 14 | 14 / 14 | 13 / 14 | 10 / 14 |
  | 6-unit charts (4) | 0 / 3 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

  - **From .35 to .45 every conclusion stands.**
    - The wide codes are complete 9 of 10.
    - The 8-unit runs split 8 and 7, and the split does not move.
    - The charts at |C| are complete read non-linearly (18 of 18), while their linear count falls as the threshold
      rises.
    - The charts at |C| + 1 pass both readouts.
  - **Outside that band:**
    - At .30 and below, the kernel readout stops discriminating. Three of four 6-unit charts, which cannot be
      one-to-one, hold at .30.
    - At .50 and above, codes that hold everywhere else begin to fail.
  - **.40 sits in the middle of the band.** The non-linear verdict on charts at |C| barely moves (18 at .30–.45, 17 at
    .50). The linear one moves at every step. So the linear failures at |C| sit at the margin of readability, not of
    content.

