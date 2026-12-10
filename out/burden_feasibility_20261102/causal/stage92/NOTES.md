# Stage 92: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 3103–3267 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 92: the quarter bank at the method's width, and a chart of the backbone (rules written 30 Nov about 13:00, before any of its runs, code or results; the user asked for both)

- **Why.** Stage 91 found two things on the quarter bank. The code holds the section at about .94 (nonlinearly),
  against the backbone's .97–.98. And the backbone keeps burden's own part where failing codes drop it. So what
  remains is lost in the head and the loss. Two ways at it:
  - **A: train at the method's width.** Stage 87 trained 10 units, but this bank's |C| is 8 (the seven factors, with
    the section counted as one), so that was |C| + 2. On the fixed bank |C| + 2 (9 units) held about half the time
    (item 51) and |C| + 3 (10 units) held 9 of 10. Stage 87's 4 of 10 fits the first. A trains at the method's
    |C| + 3 = 11 units.
  - **B: chart the backbone, no training.** Two views remove style by construction, so the backbone's shared part (GAP
    and first moments of the map, both views) is a content source that never passed through the head. B charts it,
    as the method charts a wide code, to see whether it is complete where the codes are not. It is a diagnostic
    only: CCA after training is not the method (archive §9).
- **"Complete" on this bank**, as fixed by stage 91 before its results: the seven own parts hold (the hold rule), and
  the section is read at N ≥ .948. N is an RBF SVM, 5-fold, on test subjects, the mean of T1 and FLAIR.
- **A: 11 units (Run:ai).**
  - S11cb: the frozen recipe at 11 units on `bank_causal_nofield_sections4`, seeds 56–65. These are S10cb's seeds, so
    each pair shares its data order and init seed.
  - Run through stage 87's `job.sh` (the checkout's tracked `warm.py`) as two A100 jobs of five side by side,
    `burden-s92-s11a` and `burden-s92-s11b`; about 3.5–4 hours.
  - Scored on the PC as stage 87 was:
    - the runs copied back; bundles;
    - `pool_check.py detect`;
    - the section by `section_readout.py`'s N and L;
    - charts at 7, 8, 9 and 10 units with certificates, saved so that their section can be read;
    - `panel_check.py panel`.
  - **Rule A1, complete wide codes:** works if at least 8 of the 10 S11cb codes are complete; fails at 5 or fewer;
    otherwise unresolved.
  - **Rule A2, the chart at the rule's width + 1:** every complete code's chart at its rule's width + 1 must hold and
    read the section at N ≥ .948. Works if all do; fails if half or fewer do; otherwise unresolved.
  - Described:
    - holds by the old rule;
    - N and L per code, and burden's own part;
    - rule widths and bands;
    - S11cb against S10cb, seed by seed;
    - the cross-seed scores' ranks.
  - **Expectation:**
    - A1 unresolved, with 6–7 of 10 complete. More codes should hold than at 10 units, but the section's N bar is
      strict.
    - A2 works: charts at |C| + 1 have held 17 of 17.
- **B: the backbone's shared part, charted (PC, no training).**
  - Runs: stage 87's fifteen (S10cb and S8cb).
  - Features per view, for the 2,000 training and 1,000 test subjects: the backbone's GAP (64) and the map's raw first
    moments (`models.moment_pool.spatial_moments`, 192). One GPU pass (`backbone_chart.py export`); no gauge is
    involved.
  - Chart:
    - chart_check's step 1 on those 256 features: CCA on the training fitting rows, directions kept by held-out
      agreement above max(.5, null);
    - then its chart at 8, 9 and 10 units (5 restarts), with certificates;
    - holds and the section's N on the 1,000 test subjects.
  - **Rule B, on S10cb's ten backbones:** the backbone's 9-unit chart (|C| + 1) is complete in at least 8 of 10 — the
    backbone route keeps what the head drops (works). It fails at 5 or fewer; otherwise unresolved.
  - Described:
    - the 8- and 10-unit charts;
    - S8cb's five backbones;
    - in each run, the backbone chart beside its code, complete or not;
    - s, the number of kept directions;
    - bounds and the rule's width.
  - **Expectation:**
    - Works for S10cb (8–10 of 10): the backbone keeps burden at .50–.57 and the section at .98 (stage 91).
    - S8cb's backbones lose more, 2–3 of 5: stage 47 found that narrow training costs the backbone too.
- **Order and limits.**
  - B runs now on the PC's GPU, for about 1.5–2 hours. It ends before stage 86b's scoring there, around 18:30.
  - A's two jobs were submitted with the user's OK (given 30 Nov about 13:00), beside stage 90 C on the cluster.
  - A's scoring runs on the PC after B.
  - `runs/` gets A's ten runs under new names, checked on both machines first.
- **Files:** `backbone_chart.py`, `section_complete.py`, `tests/test_backbone_chart.py`, and `causal/stage92/`
  (`submit_a.sh`, `wait_a.sh`, `score_a.sh`, `describe_a.py`, `b/`).
- **Status:** A was submitted 30 Nov 12:54 as `burden-s92-s11a` and `-s11b`. At 14:40 its runs were at step 10,950
  (0.58 s/step), so they should finish about 16:10.
  - The scoring was written at about 14:50, before any of A's results:
    - `section_complete.py` holds rules A1 and A2 and the S10cb comparison.
    - It was rehearsed on stage 87's known c10 data: 4 of 10 hold, N .938, L .866, 1 complete (s61), rule width 8,
      as stages 87 and 91 found.
  - `wait_a.sh` runs in the background on the PC. It polls the cluster every 10 minutes. When all ten runs log DONE,
    it runs `score_a.sh` with FETCH=1:
    - copy the runs back; bundles; detect; panel;
    - charts at 7–10 units with saved chart codes;
    - `section_complete.py`, writing `causal/stage92/a.txt`.
  - The scoring takes about 1.5 hours on the PC, ending well before stage 86b's scoring there, around 19:30.
- **B, read 30 Nov** (`causal/stage92/b/b.txt`): rule B fails.
  - The 9-unit backbone chart is complete in 0 of 10 S10cb runs. No backbone chart holds at 8, 9 or 10 units, in any
    of the fifteen runs: last values −.03 to +.01, so one own-part direction is lost outright.
  - Their rebuild bounds are .45–.68, against .01–.03 for the codes' charts.
  - The section is read well: N .94–.97 (S8cb .91–.96).
  - The backbone's shared part has s = 39–48 directions, mostly curves of the eight latents. Whitened, each counts
    alike, so an 8–10-unit chart cannot rebuild them and drops an own part.
  - So charting the backbone's whitened shared part does not bypass the head's trade; it does worse than the codes.
  - **Expectation:** works, 8–10 of 10: wrong.
- **A, read 30 Nov about 18:40.** The runs took 12:54–15:53 on Run:ai and were scored on the PC 15:53–18:22
  (`causal/stage92/a.txt`, `detect.txt`, `panel.txt`). The described numbers below are in `a_described.txt`, from
  `describe_a.py` (written after `a.txt`; it changes no verdict). **Both rules fail.**
  - **Rule A1 fails: 5 of 10 S11cb codes are complete** (8 needed; 5 or fewer fails).
    - Every code that holds is complete (5 of 5). At 10 units, 4 held and 1 was complete.
    - The section's N: .953–.971 in the complete codes. Over all ten it averages .945 (L .907), against S10cb's .938
      (L .866).
    - Burden's own part from the code (ridge R², T1 / FLAIR): .53–.57 in the complete codes, .38–.49 in the failures.
      S10cb's codes read .32–.54.
    - The successful seeds change with width:
      - s57, s58 and s59 failed at 10 units and are complete at 11;
      - s61, S10cb's one complete code, fails at 11;
      - s56 held at 10 and fails at 11.
  - **Rule A2 fails: 2 of 5.** The chart at the rule's width + 1 is complete only for s58 (8 units) and s63 (9 units).
    - The rule's width reads 7 in four of the five complete codes (s57–s60), one below this bank's |C| of 8.
      - Their 7-unit bounds are .052–.097, under .10, yet every 7-unit chart fails. Last values run −.03 to +.01, so
        an own part is lost outright.
      - Their bands are open at the top, because 7 was the narrowest width charted.
    - So A2 judged them at 8 units, where all of stage 87's charts failed. Here 1 of those 4 holds (s58).
    - At 10 units the same rule read 8 in 9 of 10 codes, with 7-unit bounds of .101–.134 (s59: .034).
    - On this bank the 7-unit bound straddles .10: .03–.18 across both trained widths. There is no step like the
      fixed bank's (.135–.31 at |C| − 1, .010–.033 at |C|).
  - **Described, post hoc: every complete code's 9-unit chart (|C| + 1) is complete:** 5 of 5, N .957–.977.
    - The tally of |C| + 1 charts of holding parents goes from 17 of 17 to 22 of 22.
    - Their 8-unit charts (|C|) are complete in 1 of 5.
  - **The label-free pick finds a complete code.**
    - The five complete codes take the top five cross-seed scores (.85–.90, against .62–.72 for the failures).
      Pairs right: 25 of 25.
    - In every subset of 2, 3 or 4 codes that contains a complete one, the top score is complete.
    - ρ1 separates them too (AUC 1.00; holders .32–.47, failures .51–.68).
  - **Expectation.**
    - A1 unresolved, with 6–7 complete: wrong by one (5).
    - A2 works: wrong, because the width read 7, not |C|.
  - **Reading.**
    - At |C| + 3 the quarter bank gives a complete wide code in half the seeds (1 in 10 at |C| + 2), and the
      cross-seed score finds it whenever one is there.
    - The weak step is the label-free width. Here the .10 rule reads |C| − 1, so its width + 1 is |C|, which loses an
      own part or the section.
    - Charting at |C| + 1 kept everything in 5 of 5. But on this bank only the known |C| gives that width.
- **A′, the 11-unit codes charted at 6 units too** (described only; the user asked 30 Nov about 18:35; written before
  it ran). A's charts went down to 7 units only, so a reading of 7 means "7 or less".
  - `causal/stage92/run_a6.sh` charts all ten codes at 6 units exactly as `score_a.sh` charted 7–10. It writes
    `chart_c11_scb_u6.json` and `a6.txt`: per code, each width's bound, total loss and hold, and the reading over 6–10.
  - If every complete code's 6-unit bound is above .10, the worst-direction rule reads exactly 7 here, one under |C|.
    If any is at or under .10, it reads 6 or less for that code.
  - Expectation: every 6-unit bound is above .10 (stage 87's 6-unit bounds were .175–.343), so the reading is
    exactly 7.
  - **Read 30 Nov 19:19** (18:40–19:19; `causal/stage92/a6.txt`). Every 6-unit bound is .198–.274, above .10.
    - So the worst-direction rule reads exactly 7 in four of the five complete codes (s63: 8), one under |C|. The
      under-read is by one, not more.
    - The complete codes' bands are now closed: [.052–.097, .225–.250) for the four that read 7, and [.023, .126) for
      s63.
    - All ten 6-unit charts fail. Their total loss is 1.18–1.54, about two dropped factors' worth.
    - Expectation: right.
- **Post hoc, 30 Nov about 18:35, from charts already scored (no new fits): the total rebuild loss as the width test.**
  - The idea: judge a chart by its total rebuild loss (the sum of the per-direction losses, in units of one
    direction), not by its worst direction. A dropped factor then costs the same total however thinly it is spread.
  - Tabulated over every certificate kept: fixed bank 10-unit (stages 82, 84, 85), 12- and 16-unit (stage 89 A);
    quarter bank 10-unit (stage 87) and 11-unit (stage 92).
  - **At |C| − 1, where a factor is dropped outright, the total is at least .31:**
    - fixed 10-unit parents at 6 units: .58–.85; fixed 12-unit parents at 6: .98–1.14;
    - the quarter bank's holders at 7 units: .39–.58 (10-unit parents) and .31–.64 (11-unit, complete codes).
  - **At |C| it is at most .14 from 10- and 11-unit parents.** Fixed 10-unit at 7: .04–.14; quarter 10-unit at 8:
    .05–.10; quarter 11-unit at 8: .10–.14. From 12-unit parents it is .19–.32 at 7 units, where those charts fail,
    and .09–.16 at 8.
  - **The working range.** The 21 holding parents are the fixed bank's 10- and 12-unit codes and the quarter bank's
    10-unit holders and 11-unit complete codes. In all 21, the chart one unit above the reading holds:
    - for any total-loss cut-off from .163 to .315, about a factor of two. At .25 it reads |C| in 19 and |C| + 1 in
      two (12-unit s4 and s42).
    - The worst-direction rule does the same only from .033 to .056, a narrow window that excludes its .10.
    - On stage 92's complete codes the total-loss rule reads 8 (5 of 5), and their 9-unit charts are complete (5 of 5).
  - From 16-unit parents (|C| + 9) it overshoots, reading 9 for both holders: the small losses of 16 directions add up.
    Their 10-unit charts were never fitted.
  - This was found after the results, so it is a candidate rule. It needs fresh runs, with its rules written first,
    before it counts as a finding.

