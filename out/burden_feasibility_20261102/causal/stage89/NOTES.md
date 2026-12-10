# Stage 89: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 2464–2559 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 89: label-free width checks (no training; rules written 27 Nov about 12:55, before any of its results; the user asked for it)

- **Why.** The method needs |C| twice: to train "slightly wide" and to chart down. Stage 84 B's chart width gives |C|
  without labels, but only from 10-unit parents on one bank. On ADNI |C| is unknown, so the rule must also work from a
  parent wider than needed (A), its .10 bound must not be tuned (B), it must hold on a second bank (C), and a second
  estimate that does not use the chart would make it credible (D).
- **A, the chart's width from too-wide parents (fixed bank).** Parents: stage 74's 12- and 16-unit A100 codes (seeds
  42, 3, 4; exports in `causal/pool/` from stage 82b, which found every 12-unit code holding and the 16-unit s3 and s4
  holding, s42 failing). Each charted by `chart_check.py --certificate`, unchanged, at 6, 7, 8 and 9 units. Width
  rule as stage 84 B: the smallest charted width whose worst-direction 95% bound is at most .10, else the widest.
  - Rule A: works if the rule reads 7 in all five holding parents; fails if it reads 7 in three or fewer; otherwise
    unresolved.
  - Described: every bound; whether the chart at the rule width holds; the failing parent.
- **B, the bound's threshold band (no new fits).** Per parent, the band of thresholds that gives the same width: from
  its bound at the rule width up to its lowest bound at any narrower width. Per family (one bank, one parent width),
  the band common to its holding parents.
  - Rule B, per family whose holding parents all read |C|: the .10 bound is not tuned if the common band contains .05
    to .15. Families that do not read |C| are described. Stage 84 B's 10-unit family is already known ([.033, .172),
    restated, not a new result); A's and C's families and stage 85's (when scored) are new.
- **C, stage 79 scored, plus the chart's width on the drawn bank (|C| = 10).**
  - Stage 79's 27 runs and logs are copied from the cluster, read-only, into `causal/stage89/runs79/`. None of their
    names exists on the PC (checked). Scored as `run_pc.sh 79` would score them: `width_sweep.py` measure and score
    (`--latents 10`), `width_rules.py` (`--latents 10 --bank bank_causal_nofield --borrowed-offset 0.63`), the style
    audit. Its rules are the archive's section 9 (stage 79, 26 Nov), unchanged. The per-seed reports the cluster's jobs
    wrote are not read.
  - The chart's width (new): the 12-, 14- and 16-unit codes (|C| + 2, + 4, + 6) charted at 9, 10 and 11 units with
    certificates, as stage 85 charts D13cb. Holds: the seven factors' own parts, as every drawn-bank verdict.
  - Rule C: the chart's width works on the drawn bank if it reads 10 in every holding 12-unit parent; fails if it
    reads 10 in none; otherwise unresolved. The 14- and 16-unit parents are described, as A's question on this bank.
  - Described: the lesion centre (3 of the 10 latents, which the hold rule does not cover) read from each parent's code
    and chart (5-fold kernel ridge R² on test subjects).
- **D, cross-width completeness (a new rule, no chart).**
  - Idea: every content-only code is a function of the content, and a wider code's spare units are curves of the same
    content (item 63). So a code holding all the content predicts every wider code's shared content, and a code
    missing a direction cannot. The narrowest width at which some seed's code does so is the cosine's matched width
    |C| + 1.
  - Codes: each bank's sweep at every width. Fixed bank: stage 74's A100 codes (4, 5, 6, 7, 8, 9, 10, 12 and 16 units
    × seeds 42, 3, 4). The 4- to 10-unit runs are copied read-only into `causal/stage89/runs74/` and exported into
    `causal/stage89/pool74/`, because the 8- to 10-unit names are this PC's stage 64–65 runs; 12 and 16 come from
    `causal/pool/`. Drawn bank: stage 79's 27 codes.
  - Score: q(A | B) of `panel_check.py` (least squares plus RBF kernel ridge from A's shared variates to B's, worst
    direction, against B's own other view) for every code A against each of the bank's three 16-unit codes B (B ≠ A).
    A's score is the minimum over the Bs; a width's score is its best seed's.
  - k_D = the smallest width whose score is within 5% of the range (narrowest width's score to the highest width's
    score) below the highest, the convention of E-W's rules 1 and 3.
  - Rule D, per bank: passes if k_D is within one unit of |C| + 1 (8 fixed, 11 drawn). Passing on both banks gives |C|
    = k_D − 1 without labels or a chart.
  - Described: each width's score per seed; the scores beside width_sweep's own-part reference (k_own).
- **Expectation, written before any result.**
  - A fails: the rule reads 7 where the 8-unit chart held (12-unit s42 and s3) and wider elsewhere (12-unit s4, both
    16-unit holders), because the chart's finite-sample limit (item 66) also inflates its rebuild error.
  - B passes for the 10-unit and drawn 12-unit families.
  - C: stage 79's own expectation stands (rule 1 overshoots; rule 2 passes with the bank's own offset and is marginal
    with the borrowed one; rule 3 noisy). The chart reads 10 in the holding 12-unit parents (works).
  - D: passes on both banks (8 fixed; 11 or 12 drawn, the lesion position arriving late).
- **Order and limits.** No training and no Run:ai jobs. If stage 85's scoring starts (its `wait.log` stops counting
  runs), every heavy part here runs with at most 4 threads until 85 is scored. `runs/` and `run_pc.sh` are untouched.
- **Files:** `causal/stage89/` (`runs79/`, `runs74/`, `pool74/`, `chart_{a,c}_u*.txt`/`.json`, `charts/`, `width_*`,
  `cross_width.*`, `width_checks.txt`/`.json` (A, B, C), `run_stage89.sh`, `figures/` with `.csv` twins);
  `width_checks.py`; `plot_stage88_89.py`. The bands went into `width_checks.txt`, not a separate `bands.txt`.
- **Read 27 Nov about 15:50; style audit read 16:00:**

  | part | rule | result | verdict | expectation |
  |---|---|---|---|---|
  | A, too-wide parents | 7 in all 5 holding parents | 7 in 4 of 5 (12-unit 3 of 3; 16-unit s3 7, s4 8) | unresolved | fails: wrong |
  | B, threshold band | contains .05–.15 | 10-unit [.033, .172) passes; 12-unit [.077, .191) fails | mixed | passes: wrong for 12 |
  | C, stage 79's rule 1 | elbow within 1 of 11 | 8 (per seed 14, 8, 10) | fails | overshoot: wrong direction |
  | C, rule 2, own offset | within 1 of 11 | 9.54 → 11 (per seed 10, 11, 11) | passes | right |
  | C, rule 2, borrowed .63 | within 1 of 11 | 8.26 → 9 | does not transfer | right |
  | C, rule 3 | within 1 of 11 | 8 (per seed 10, 9, 8) | fails | noisy: right |
  | C, the chart's width | 10 in every holding 12-unit parent | no drawn-bank parent holds | described only | works: not testable |
  | D, fixed bank | k_D within 1 of 8 | 10 | fails | passes: wrong |
  | D, drawn bank | k_D within 1 of 11 | 16 | fails | passes: wrong |

  - **A: from wider parents the bound lets an incomplete chart through.** Every 7-unit chart of a 12- or 16-unit
    parent fails the hold rule, yet their bounds are .042–.082, under .10. The 10-unit parents' 7-unit charts held at
    .010–.033. So the .10 bound certifies |C| from 10-unit parents only; from wider ones a lost own part costs less
    than .10 of a whitened direction. 8-unit charts hold for 12-unit s42 and s3 only (as stage 82b).
  - **C: no drawn-bank code holds at any width** (12, 14, 16 units; stage 79's own-part reference saturates at 14,
    weakest factor .35 at 16). Their charts read 9 in 7 of 9 parents (10 once, 11 once): one short of |C|, like stage
    84's incomplete seed 4. Every chart keeps the lesion centre (R² .83–.96, as its parent .82–.94): the position
    takes the capacity and the weak factors go, as in item 39. Stage 85's D13cb is the drawn-bank test with holders.
  - **D: on the fixed bank the score jumps exactly at |C| + 1** (best of 3 seeds: .10 at 7 units, .75 at 8) and then
    creeps to .89 at 16, so the 5% rule reads 10. A largest-jump rule would read 8 (post hoc, not the written rule).
    On the drawn bank it rises steadily to 16 with no jump (.29 at 10, .45 at 11, .60 at 12, .79 at 16), as expected
    when no code is complete.
  - **Style (stage 79's audit): no code carries style at any width on the drawn bank either.** Each view's gain,
    bias and noise read at most .01 from the trained codes (boosting ≤ 0), against up to .41 (.52 boosted) from
    the untrained twins; the pooled features keep gain (~.6). As item 63 on the fixed bank.
  - **Reading.** On the main bank the label-free signals point at the right width (A reads 7 from 12-unit parents; D
    jumps at 8), but both written rules are too loose or too strict: the chart's .10 bound passes incomplete charts
    from parents wider than |C| + 3, and D's 5% plateau overshoots. The drawn bank cannot test either rule because
    nothing is complete there. For ADNI: train near |C| + 3 (where the bound and the holds agree) rather than wide,
    so the two-pass procedure needs its first pass's width estimate from D's jump or from TwoNN, both checked only on
    the fixed bank. Figures: `causal/stage89/figures/stage89_charts.png`, `stage89_D.png`, `stage79.png`.

