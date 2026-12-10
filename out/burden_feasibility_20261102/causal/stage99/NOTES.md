# Stage 99: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 3694–3793 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 99: too wide — do the causal estimates get worse, and does charting down bring them back? (rules written 1 Dec about 10:19, before its runs; the user asked for it)

- **Why.** The user wants to show that the best causal estimates come at a lower width than a too-wide code's. Wider
  than |C|, a code keeps the content but spreads it over spare units (curves, finding 2), so the effect estimator
  works in more dimensions than the content has. The benchmark's rbf learner adds 128 kernel features whose width is
  set by the code's (gamma 1 / d), so spare units dilute them.
- **Runs.** The frozen recipe on the main bank (code batches, 20,000 steps) at 16, 24 and 32 units (|C| + 9, + 17,
  + 25), seeds 76–80.
  - Three A100 jobs of five: `burden-s99-c16`, `-c24` and `-c32`.
  - Names `…fixedpos_abl_codebatch_predict1_cW_20k_a100_sN`; labels `cW_f99_sN`.
  - Job script `stage99/job.sh WIDTH SEED…`: stage 85's `acb` arm with the width as an argument, through the
    checkout's tracked `warm.py` (stage 86's, `69506dc9…`).
- **References,** benchmarked in the same run, so every arm sees the same simulated tasks:
  - stage 97's ten 10-unit codes, and their 7- and 8-unit charts;
  - stage 74's 12- and 16-unit codes (seeds 42, 3, 4);
  - stage 95's 8-unit codes, holders and failures.
- **Scoring** (PC, as stage 97's):
  - bundles, and `pool_check.py detect` (the linear hold rule);
  - each new code charted at 7 and 8 units (`chart_check.py --certificate --save`, labels `s99_…`);
  - stage 96's two readouts, and chart bundles;
  - the causal benchmark: effects with the rbf learner (the rules) and the linear learner (described); discovery
    with the rbf decoder (described).
- **Measure:** an arm's bias, the mean signed error of its effect estimate over the benchmark's ten simulated tasks
  (as in stages 95 and 97), per view. A group's value is the mean over its complete codes (the linear hold rule).
- **Rules** (both views each):
  - V1, too wide costs. The complete 24- and 32-unit codes, pooled, have a mean bias at least .02 above the complete
    10-unit codes': works. Under .01 above in both views: fails. Otherwise unresolved. If fewer than four of the ten
    are complete, V1 is unresolved, and it is read on all ten as a description.
  - V2, charting down recovers. The 8-unit charts of those complete 24- and 32-unit codes have a mean bias at least
    .02 below their parents': works. Under .01 below in both views: fails. Otherwise unresolved.
  - V3, back to the reference. Those 8-unit charts sit within .02 of the 10-unit codes' 8-unit charts: works. .04
    or more above in either view: fails. Otherwise unresolved.
- **Described:**
  - the 16-unit codes, the middle step, with stage 74's 12- and 16-unit codes;
  - how many codes are complete at each width, by both readouts, and the rebuild bound at 7 and 8;
  - the 7-unit charts;
  - every group's bias against width, and the oracle factors' bias (the ideal);
  - the linear learner's bias, and discovery F1 with the rbf decoder.
- **Expectation:**
  - V1 works, about .02–.05 above. At 10 units the codes already sit .007 / .005 above the 8-unit holders (stage 95).
  - V2 works.
  - V3 unresolved. Charts from parents two to four times too wide keep less of the content: stage 89 A's rebuild
    bounds at 7 units were .042–.082 from 12- and 16-unit parents, against up to .037 from 10-unit ones.
  - Moderate confidence.
  - A caveat fixed now: any cost belongs to this learner, whose kernel width follows the code's width. A learner
    tuned for each width might pay less.
- **What follows:**
  - V1 and V2 work: the chart is more than compression. Training too wide costs the causal estimates, and charting
    down to |C| + 1 brings them back, so the best estimates arrive at a lower width than the trained one.
  - V1 fails: width past |C| costs this estimator nothing. The case for charting then rests on completeness and
    linear readability.
  - V3 fails: train slightly wide (10 units), not far too wide, because charts from far-too-wide parents keep a cost.
- **Order and limits:** about 4 hours of training if the three jobs run together, then about 3 hours of scoring on
  the PC (30 charts on the GPU). The scoring waits while another runs on the PC.
- **Files:** `causal/stage99/` (`job.sh`, `submit_stage99.sh`, `score_stage99.sh`, `wait_and_score.sh`,
  `summary.py`).
- **Submitted 1 Dec 10:20** as `burden-s99-c16`, `-c24` and `-c32`, at the user's request ("we should run some runs
  that are too wide"). The checks passed:
  - `runai` could list jobs;
  - the run names are new on both machines;
  - the cluster's tracked `warm.py` is stage 86's (`69506dc9…`);
  - `stage99/job.sh` arrived intact (sha256 `94416e68…`).

  All three were running at 10:21, beside the other session's `burden-s90-c3`. `summary.py` was tested on stand-in
  data. The watcher (`wait_and_score.sh`, log `wait.log`) scores once all fifteen runs log DONE.
- **Read-only use by the other session** (recorded in its stage 90 C3 block before any result): it reads the 7- and
  8-unit chart certificates (`worst_upper95` in `chart_u7.json` and `chart_u8.json`) of the 24- and 32-unit codes as
  a control for C3.
- **Scored 1 Dec 16:14–18:49** (`causal/stage99/summary.txt`, `score.log`). Training ended about 16:10: the 16- and
  24-unit jobs ran at about 1 s per step, against the 32-unit job's 0.6.
- **Read 1 Dec 19:55 (item 79). V1 fails, V2 fails, V3 is unresolved.**
  - All 15 codes are complete, read linearly and non-linearly (last values .58–.67).
  - **V1 fails:** the ten 24- and 32-unit codes' bias is .079 / .074, against the 10-unit codes' .080 / .073
    (−.001 / +.001). Training too wide costs this estimator nothing. The 16-unit codes sit at .083 / .069.
  - **V2 fails:** their 8-unit charts' bias is .121 / .109, .043 / .036 above the parents. Charting down adds a cost
    instead of removing one.
  - **V3 unresolved:** those charts sit .029 / .029 above the 10-unit codes' 8-unit charts (.092 / .080).
  - Described:
    - Past 10 units the trained codes' bias does not move with width: 10 units .080 / .073, 16 .083 / .069, 24
      .076 / .069, 32 .082 / .078 (stage 74's 12- and 16-unit codes .090 / .078 and .108 / .087, from 3 and 2
      codes). The 8-unit codes that hold stay the best (.067 / .057), and those that fail the worst (.115 / .113).
    - Charts cost more the wider the parent. 8-unit charts: .092 / .080 from 10 units, .105 / .086 from 16, .113 /
      .103 from 24, .130 / .115 from 32. 7-unit charts: .092 / .078, .112 / .093, .131 / .122, .148 / .139.
    - Rebuild bounds (worst direction, 95%): at 8 units .047–.075 from 16-unit parents, .122–.271 from 24-unit and
      .191–.372 from 32-unit ones; at 7 units .076–.138, .200–.367 and .262–.505. The chart-width rule (bound at most
      .10) reads 7 or 8 for 16-unit parents and more than 8 for every 24- and 32-unit parent.
    - Linear holds: 3 of the 15 8-unit charts (c16 s76 and s80, c32 s78) and none of the 7-unit charts. Every chart
      is complete read non-linearly.
    - The linear learner orders everything the same way with larger biases. Discovery with the rbf decoder is flat
      across widths and charts (image–tabular F1 .92–.97).
  - **Expectation** (V1 works, .02–.05 above; V2 works; V3 unresolved): V1 and V2 wrong; V3 right by the letter.
  - **Reading.** The user's idea was that the best causal estimates come at a lower width than a too-wide code's. On
    this benchmark they do not. Past 10 units the estimates are flat, and the only narrower codes that beat them are
    8-unit runs that happen to hold (about half the seeds). Charting costs, and costs more from a too-wide parent.
    So, as "What follows" put it, the case for the chart rests on completeness at |C| and linear readability, not on
    the estimates. The method should chart from a parent slightly wider than |C| (10 units), where the chart costs
    about .01.
  - For the other session's C3 control: no 24- or 32-unit parent meets .10 at 8 units, so on a bank with |C| = 7 the
    label-free width also climbs once training is far too wide (recorded in its stage 90 block).

