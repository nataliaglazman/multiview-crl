# Stage 86: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 2205–2294 of `HANDOFF_archive_20261210.md`).
It holds Stage 86, Stage 86b.
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 86: slow learning or a stable trade?

- **Runs:** stage 81's two codes continued from their 60,000-step models to 120,000 steps (same flags and seeds,
  `--init-run`, a checkpoint every 10,000), both in one A100 job (`burden-s86-cont`, submitted 27 Nov 10:36).
- **Rules:** seed 4 is repaired if it holds at some checkpoint and every later one; a stable trade if its last value
  stays under .10 in both views at every checkpoint; otherwise unresolved. Seed 42 is stable if it holds at every
  checkpoint; lost if it fails at 120,000. Seed 4 repaired means both failures were slow learning; a stable trade
  means at least one matched-width failure is not.
- **Expectation:** seed 4 a stable trade (its ventricle–burden direction crosses .40 by about 80,000, its gap does
  not close); seed 42 stable.
- **Files:** `causal/stage86/`, `continue_check.py`. Its watcher scores it after stage 85's scoring finishes.
- **Early look (27 Nov 15:00; checkpoints to 80,000 for seed 42 and 90,000 for seed 4, copied into a scratch folder;
  not the verdict).** Their bundles under `causal/` are re-made by the watcher's scoring.
  - Seed 42 holds at every checkpoint, its last value rising: .44 / .43 at 60,000, .49 / .45, .52 / .50 at 80,000.
  - Seed 4 fails at every checkpoint, its last value .01–.03 in both views. The lost direction no longer rotates
    (left–right +.61, ventricle +.56, burden −.45 at each); left–right's own part is .47–.50 (seed 42: .81–.85). Its
    ventricle–burden worst reads .35, then .38 / .41 at 90,000.
  - So far: seed 4 a stable trade, seed 42 stable, as expected.
- **Read 27 Nov 22:08 (item 72): seed 42 stable, seed 4 unresolved, so stage 86 is unresolved.**

  | steps | seed 42: last T1 / FLAIR | seed 4: last T1 / FLAIR | seed 4: ventricle–burden worst |
  |---|---|---|---|
  | 60,000 (the start) | .44 / .43 holds | .01 / .01 | .35 / .34 |
  | 80,000 | .52 / .50 holds | .03 / .03 | .35 / .35 |
  | 100,000 | .55 / .55 holds | .07 / .07 | .42 / .44 |
  | 120,000 | .57 / .55 holds | .09 / .10 | .47 / .47 |

  - Seed 42 holds at all seven checkpoints and keeps improving; its curves fall from 2 to 1. Expectation: right.
  - Seed 4 fails at every checkpoint. Its last value stays under .10 through 110,000 and reaches .1046 in FLAIR at
    120,000, so by .005 at the last checkpoint it is not a stable trade. The ventricle–burden direction crosses .40
    at 100,000 (expected about 80,000). The lost direction settles on left–right (weight +.61 → +.72, own part .47 →
    .42), with ventricle and burden falling behind it.
  - **Reading.** Neither failure is a fixed trade: both lost directions move with training. But seed 4's rises about
    .015 per 10,000 steps, so at six times the recipe it is a quarter of the way to holding. In practice a
    matched-width failure is not repaired by any affordable training, which fits stage 88's reading (a slightly worse
    optimum that training leaves slowly).

### Stage 86b: seed 4 to 180,000 steps (rules written 28 Nov about 01:10, before the run; the user asked for it)

- **Why.** At 120,000 steps seed 4's last value had crept from .01 to .10, about .015 per 10,000 steps (stage 86).
  Does it go on to hold, keep creeping, or stop?
- **Run:** stage 86's seed 4 continued 60,000 more steps from its final model (the same weights as its scored
  120,000-step checkpoint) to 180,000, nine times the recipe: the same flags and seed, `--init-run`, a checkpoint every
  10,000, one A100 job (`burden-s86b-cont`). The submit script checks that the cluster's start model is the PC's and
  that its `warm.py` is the one stage 86 ran (sha256).
- **Rules** (seed 4, both views; the start is stage 86's reading at 120,000, last .09 / .10):
  - repaired: it holds at some checkpoint and at every later one;
  - still creeping: not repaired, and its last value averaged over 170,000 and 180,000 is at least .15 in both views
    (.05 or more above the start);
  - stalled: neither.
  - Repaired means seed 4's failure was slow learning, repaired by nine times the recipe; still creeping, slow
    learning that no affordable training repairs; stalled, the repair stops short of holding.
- **Expectation:** still creeping. At stage 86's pace (.015–.02 per 10,000 steps) the last value reaches about .20 at
  180,000, far from .40.
- **Files:** `causal/stage86b/` (`job.sh`, `submit_stage86b.sh`, `score_stage86b.sh`, `wait_and_score.sh`);
  `continue_check.py --stage 86b` (2 more tests; stage 86's summary reproduces unchanged).
- **Submitted 30 Nov 09:29** (the checks passed: start model sha256 `b3fdca7c…`, warm.py stage 86's). The watcher
  (`wait_and_score.sh`, log `wait.log`) fetches and scores when the run logs DONE.
- **Scored 30 Nov 18:11–18:31.** The run logged DONE at 18:11. `score_stage86b.sh` now waits while another scoring
  runs on the PC, so it waited for stage 92 A's until 18:26. Results: `summary.txt`, `detect.txt`.
- **Read 30 Nov 18:35 (item 74): still creeping, as expected.**

  | steps | last T1 / FLAIR | ventricle–burden worst T1 / FLAIR | ρ1 |
  |---|---|---|---|
  | 120,000 (the start) | .09 / .10 | .47 / .47 | .47 |
  | 130,000 | .14 / .14 | .49 / .49 | .43 |
  | 140,000 | .16 / .14 | .49 / .49 | .37 |
  | 150,000 | .16 / .15 | .52 / .53 | .47 |
  | 160,000 | .15 / .17 | .53 / .53 | .42 |
  | 170,000 | .16 / .18 | .52 / .52 | .39 |
  | 180,000 | .19 / .16 | .54 / .53 | .42 |

  - **Seed 4 fails at every checkpoint.** Its last value averaged over 170,000 and 180,000 is .174 / .169, at least
    .15 in both views: still creeping. Expectation: still creeping, right. The expected level, about .20 at 180,000,
    was a little high (.19 / .16).
  - **The climb is slowing.**
    - Most of the rise came in the first 10,000 steps: +.05 / +.03.
    - Since 130,000 it has gained about .01 (T1) and .005 (FLAIR) per 10,000 steps, against stage 86's .015.
    - On a straight line at that pace, it would reach .40 after roughly 200,000 (T1) to 500,000 (FLAIR) more steps.
  - **Only the last value keeps it failing.**
    - The ventricle–burden worst rises and stays above .40 (.49–.54).
    - The lost direction stays on left–right. Its T1 weights at 180,000 are left–right +.76, ventricle +.46, burden
      −.33, and left–right's own part is .40–.45.
    - It still spends two units on curves; holders spend one.
    - ρ1 moves between .37 and .47 with no trend.
  - **Reading.** Seed 4's failure is slow learning that no affordable training repairs. Nine times the recipe takes
    its lost direction from .01 to under .20, and the climb is slowing. Three times the recipe repaired seed 42 (item
    70), so longer training repairs some matched-width failures and not others. The fix is not more steps: train
    wide and pick by the cross-seed score (findings 6–7).

