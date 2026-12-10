# Stage 102: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 3956–4048 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 102: do the codes still hold the factors when the factors are drawn independently? (no training; rules written 1 Dec about 16:00, before any of its results; the user agreed to it)

- **Why.** On the main bank the factors are correlated (brain–ventricle .80, ventricle–burden .83), so a readout can
  read a factor partly through its causes. On a bank with the same renderer and independent factors, a code that
  holds each factor should keep holding it, and a readout fitted on the main bank should keep working. Codex
  proposed this shift as the last test for its term. It also bears on the paper's claim that a complete code holds
  the factors themselves, so it is run on the codes we have.
- **Bank.** `bank_nofield_fixedpos`: the main bank's renderer (field off, the lesion at the same fixed site) with
  the factors drawn independently (no `--causal`).
  - Its 1,000 test subjects are kept when all seven factors lie inside the main bank's training range (min to max
    over its 2,000 training subjects). That keeps 606, whose factors correlate at most .09 (counted before these
    rules).
  - Temporal and sulcal vary more there than on the main bank (SD .83 and .74, against .50 and .49).
- **The frozen pipeline.** Each encoder as trained, with its stored gauge, and the main bank's own residual (its
  population mask, mean image, 16 PCA directions and scale), rebuilt with `residual_bank.py`'s functions.
  - On the main bank's test subjects the rebuild matches the stored residuals to float16 precision (largest
    difference .004 / .002, checked before these rules).
  - The independent bank's own residuals, fitted to its own population, are not used.
- **Codes:**
  - stage 95's fifteen 8-unit codes (8 hold, 7 fail);
  - stage 97's ten 10-unit codes (s66–75; all ten hold on the main bank);
  - their 7- and 8-unit charts. Each is refitted on its parent's training codes from the main bank with
    `chart_check.py`'s own functions and seeds, then applied unchanged to the parent's codes on the independent
    bank. Refitting s66's 7-unit chart reproduced the saved one exactly (checked before these rules); every refit is
    compared with its saved chart.
  - Described only: stage 99's 16-, 24- and 32-unit codes (s76–80).
- **Readouts,** on the 606 subjects:
  - Holding: the hold rule refitted on the independent bank (5-fold ridge). There the own parts are the factors
    themselves. Charts are also read with stage 96's kernel readout.
  - Frozen readout: per factor and view, a ridge readout fitted on the main bank's 1,000 test subjects and applied
    unchanged. Its R² is set against the refitted readout's 5-fold R² on the same subjects. Their difference, the
    drop, does not depend on how much each factor varies.
- **Rules:**
  - K1, holders keep holding: at least 7 of the 8 8-unit holders hold on the independent bank: works. 5 or fewer:
    fails. 6: unresolved.
  - K2, the method's parents keep holding: at least 9 of the ten 10-unit codes hold: works. 7 or fewer: fails. 8:
    unresolved.
  - K3, the method's output: the 7-unit charts, read non-linearly (stage 96's kernel readout), hold in at least 9 of
    10: works. 7 or fewer: fails. 8: unresolved.
  - K4, frozen readouts transfer: across the complete codes (the 8-unit holders and the 10-unit codes), the median
    of each code's worst drop (the largest over the seven factors and two views) is at most .10: works. Above .20:
    fails. Otherwise unresolved.
- **Described:** the failures (a shift cannot add content, so they should keep failing); the 8-unit charts, read
  both ways; frozen linear readouts of the charts; all 1,000 subjects, including those outside the range; which
  factors drop; stage 99's wide codes.
- **Expectation:**
  - K1 and K2 work: completeness belongs to the code, and the rendering is unchanged.
  - K3 unresolved or fails. The chart is an MLP fitted to its parent's codes on the main bank, where the factors lie
    near a thin correlated surface. Codes from the independent bank lie off that surface, where the chart was never
    fitted.
  - K4 unresolved. Even a complete code's ridge readout leans on a factor's causes where the factor's own direction
    reads noisily, and that part breaks here.
  - Moderate confidence.
- **What follows:** if K3 fails, the method's 7-unit output holds the content only on the population it was fitted
  to. The paper would then report the chart as tied to its training distribution, with the chart at |C| + 1 or the
  wide code as the safer output.
- **Order and files:** after stage 101; about 2 hours on the PC (40 exports and 20 chart refits on the GPU).
  `causal/stage102/` (`shift_export.py`, `shift_check.py`, `run.sh`); codes in `causal/stage102/codes/`; outputs
  `shift.json` and `summary.txt`.
- **Tested 1 Dec 16:20** (after the rules) on two codes and s66's charts: the exports run (about 15 s each), and the
  refitted charts match the saved ones to 1e-6. Queued at 16:25 to start once stage 99's scoring ends
  (`after99.sh`, log `after99.log`). The independent bank's residuals through the main pipeline are cached in
  `causal/stage102/cache/` (1 GB; rebuilt on demand).
- **Ran 1 Dec 18:53–19:57** (`causal/stage102/summary.txt`, `shift.json`, `run.log`): 38 exports (two were made in
  the test), then the check. The refitted charts match the saved ones to 4e-6 and give stage 97's verdicts on the
  main bank.
- **Read 1 Dec 20:05 (item 81). K1, K2 and K3 work; K4 fails.**
  - **K1 works:** 8 of 8 holders hold on the independent bank (last values .49–.75).
  - **K2 works:** 10 of 10 10-unit codes hold (.50–.71).
  - **K3 works:** 10 of 10 7-unit charts hold read non-linearly.
  - **K4 fails:** the complete codes' median worst drop is .222 (range .166–.258). The factors with causes drop
    (medians ventricle .14 / .18, burden .22 / .15, thickness .12 / .10, temporal .10 / .13, sulcal .11 / .09). The
    two without causes do not (brain .01 / .01, lr .01 / .01).
  - Described:
    - Failures stay failing: 6 of 7 linearly on the kept subjects. s15 is borderline (last .39 / .41) and holds read
      non-linearly. Their worst drops (median .247) are like the complete codes', so the drop marks the readout, not
      the code.
    - Stage 99's 16-, 24- and 32-unit codes: all 15 hold (last values .57–.77); worst drops .15–.27.
    - Linear holds of the charts: 7-unit 6 of 10 on both banks, but not the same six (the main bank fails s67, s68,
      s72 and s73; the independent bank s67, s68, s71 and s74). 8-unit 8 of 10 on both (the main bank fails s68 and
      s71; the independent bank s71 and s74). Linear readability at |C| sits near the .40 line and moves with the
      population.
    - The charts' frozen readouts drop more: 7-unit .22–.56, 8-unit .21–.40.
    - On all 1,000 subjects, including those outside the range, three borderline cases flip to holding (s15, and
      s74's 7- and 8-unit charts); none flips the other way.
  - **Expectation** (K1 and K2 work; K3 unresolved or fails; K4 unresolved): K1 and K2 right. K3 wrong: the chart
    carries over to codes off the correlated surface, within the training range. K4 worse than expected.
  - **Reading.** Completeness belongs to the code and survives a change in how the factors are correlated: every
    complete code and every chart still holds all seven factors when they are drawn independently. What does not
    carry over is a readout fitted under the old correlations. It reads each caused factor partly through its
    causes, and loses .1–.2 R² when that link breaks, whichever code it reads. So readouts must be refitted when the
    factors' correlations change; the code itself does not need to change.

