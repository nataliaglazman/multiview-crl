# Stage 97: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 3543–3654 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 97: the method end to end on fresh seeds (rules written 30 Nov about 21:15, before its runs; the user asked for it)

- **Why.** Most of the method's evidence comes from codes already seen: stages 82, 85 and 87, and their re-reads in
  stages 95 and 96. This stage runs the whole method on ten seeds that no bank has used, with every step's rule written
  first. That includes stage 96's two senses of completeness and stage 95's causal outputs.
- **Runs.**
  - The frozen recipe at 10 units on the main bank: stage 85's F10cb arm, through the cluster's existing
    `stage85/job.sh acb` (checksum checked against the PC's) and the checkout's tracked `warm.py`.
  - Seeds 66–75, 20,000 steps each, as two A100 jobs of five: `burden-s97-a` (66–70) and `burden-s97-b` (71–75).
  - Names `…fixedpos_abl_codebatch_predict1_c10_20k_a100_sN`; labels `c10_f97_sN`.
- **Scoring** (on the PC, as in stages 85, 95 and 96):
  - bundles, `pool_check.py detect` (the linear hold rule, and ρ1), and `panel_check.py panel` (the cross-seed
    scores);
  - every wide code charted at 6, 7 and 8 units (`chart_check.py --certificate --save`, labels `s97_…`);
  - stage 96's two readouts (`nonlinear_complete.py`) of the wide codes and the charts;
  - the causal benchmark on the wide codes and their 7- and 8-unit charts: the rbf learner for effects, and the rbf
    decoder for discovery.
- **Rules.**
  - F1, the wide codes are complete (the linear hold rule): works at 8 or more of 10; fails at 6 or fewer. Stages 82
    and 85 had 9 of 10.
  - F2, the pick. Of the 120 triples of seeds, take those with at least one complete wide code. The top cross-seed
    score within the triple must be complete: works at 95% or more; fails under 85%.
  - F3, the label-free width: the smallest of 6, 7 and 8 units whose worst-direction rebuild bound (95%) is at most
    .10. Works if every complete wide code reads 7, or all but one; fails if three or more read otherwise.
  - F4, charts at |C| = 7 are complete read non-linearly (stage 96's kernel readout: both measures at least .40 in
    both views). Works if the charts of all complete codes but at most one hold; fails if three or more do not.
  - F5, charts at |C| + 1 = 8 are linearly readable (the hold rule). Thresholds as in F4.
  - F6, the whole method. In each triple with a complete code, the pick's 8-unit chart must pass the linear hold
    rule: works at 90% or more of those triples; fails under 75%. Described: the pick's 7-unit chart read
    non-linearly.
  - F7, causal answers kept. The 8-unit charts of complete codes keep their parent's estimates: the rbf learner's
    bias within .02, and image–tabular F1 with the rbf decoder within .05, in both views. Works in 80% or more of
    them; fails at 60% or less.
- **Expectation:** F1 works (9–10 of 10). F2 works (about 100%). F3, F4 and F5 work. F6 works (95–100%). F7 works.
- **What follows:** if all of them work, every step of the paper's method claim is pre-registered on fresh seeds:
  - identify wide (F1);
  - pick without labels (F2);
  - the label-free width (F3);
  - complete at |C| (F4);
  - linearly readable at |C| + 1 (F5);
  - end to end (F6);
  - causal answers kept (F7).

  Any rule that fails is reported as the method's limit at that step.
- **Order and limits.**
  - The two jobs take about 4 hours.
  - Scoring runs on the PC after both finish: 30 charts on the GPU, the readouts and the benchmark, about 2 hours. It
    waits while any other scoring runs.
  - Nothing else is trained.
- **Files:** `causal/stage97/` (`submit_stage97.sh`, `score_stage97.sh`, `wait_and_score.sh`, `summary.py`, outputs).
- **Submitted 30 Nov 21:21** as `burden-s97-a` and `burden-s97-b`, at the user's request. The checks passed: the run
  names are new on both machines, the cluster's `stage85/job.sh` is the PC's (sha256 `af68a59c…`), and its tracked
  `warm.py` is stage 86's (`69506dc9…`).
- **Added before any result (30 Nov about 21:30): a threshold sweep.** Stage 98 applies to these codes too. F1, F4
  and F5 are also read at every threshold from .30 to .50. The verdict at .40 stays the rule; the sweep says how far
  it carries.
- **Read 1 Dec 03:00 (item 78): F1–F4 work; F5, F6 and F7 are unresolved.** All ten runs had finished by 01:16;
  scoring ran 01:16–02:56 (`causal/stage97/summary.txt`).

  | rule | result | verdict |
  |---|---|---|
  | F1, wide codes complete (linear rule) | 10 of 10 (last .40–.61) | works |
  | F2, the pick is complete | 120 of 120 triples | works, but not a test here |
  | F3, the label-free width | 7 in 10 of 10 | works |
  | F4, charts at \|C\| = 7 complete, read non-linearly | 10 of 10 (lowest value .545) | works |
  | F5, charts at \|C\| + 1 = 8 linearly readable | 8 of 10 (s68 and s71 fail) | unresolved |
  | F6, the pick's 8-unit chart passes the linear rule | 93 of 120 triples (78%) | unresolved |
  | F7, 8-unit charts keep their parent's causal estimates | 7 of 10 | unresolved |

  - **F2 tests nothing here:** every wide code is complete, so any pick is right. The pick is tested where failures
    exist (stages 85 and 87, finding 7).
  - **F5's two failures differ.**
    - s68's parent is the weakest wide code (last .45 / .40, at the bar in FLAIR). Its chart keeps the parent's own
      parts within .04 and reads .42 / .37. It inherits a thin margin.
    - s71's parent is strong (.60 / .58). Its 8-unit chart reads burden (.62 → .47 / .42) and sulcal depth (.73 / .77
      → .55 / .57) less linearly: last .38 / .33. Its 7-unit chart holds linearly (.50 / .49), so the fault is this
      chart's fit, not the parent.
    - Both keep the content: read non-linearly they are complete (.63 / .63 and .62 / .62), and their rebuild bounds
      (worst direction, 95%) are .003 and .020.
  - **F6 follows from F5.** The pick lands on s68 in 15 triples and on s71 in 12: 93 of 120. Described: the pick's
    7-unit chart, read non-linearly, is complete in 120 of 120.
  - **F7's three moves are just over the line.** The bias of s69, s71 and s75 rises .021–.026 in T1 (the bound is
    .02); image–tabular F1 stays within .025. On average the charts' bias is .092 / .080 against their parents'
    .080 / .073, about .01 higher. In stage 95, codes that failed at matched width sat about .05 above those that held.
    Over stages 95 and 97, 15 of 19 charts keep their parent's estimates.
  - **Described, causal outputs** (T1 / FLAIR; rbf learner for the bias, rbf decoder for discovery):

    | codes (10) | bias | image–tabular F1 | skeleton F1 |
    |---|---|---|---|
    | 10-unit parents | .080 / .073 | .949 / .952 | .906 / .923 |
    | 8-unit charts | .092 / .080 | .952 / .954 | .913 / .923 |
    | 7-unit charts | .092 / .078 | .960 / .951 | .925 / .914 |

  - **Threshold sweep** (codes holding at .30, .35, .40, .45, .50): F1 10, 10, 10, 9, 6; F4 10 at every threshold;
    F5 10, 9, 8, 6, 5. F4 carries across the whole range. F5 would work at .35 and fail at .45.
  - Described: read linearly, the 7-unit charts hold in 6 of 10. The best linear compression to 8 units holds in 0 of
    10.
  - **Post hoc, label-free, one case each:**
    - How linear a chart is in its parent's code (ridge R² of its units) does not flag the failures. s68's 8-unit
      chart is among the most linear (.99), and s74's, which holds, is the least (.91, s71's .94).
    - The rebuild bound flags s71: its 8-unit chart's .020 is the largest of the ten (the others .002–.013). It does
      not flag s68 (.003).
  - **Expectation:** F1–F4 right. F5 (works), F6 (95–100%) and F7 (works) were too high.
  - **What follows, as fixed before:** the steps that work are now tested on fresh seeds: identify wide, the
    label-free width, and complete at |C|. The pick passed only because every code was complete. The method's limits
    are at the steps that did not work. Linear readability at |C| + 1 holds in 8 of 10 charts and depends on the
    threshold. The causal estimates stay within the tight bounds in 7 of 10.
  - **Reading.** The theorem's own claim, a complete code at exactly |C|, replicates end to end on fresh seeds. The
    pick's 7-unit chart, read non-linearly, is complete in every triple. A linear read one unit wider is usually
    there, but not always: 8 of 10 here, 25 of 27 over all stages. So the method's output is the |C| chart read
    non-linearly. |C| + 1 is an option for linear tools, and it needs its own check.

