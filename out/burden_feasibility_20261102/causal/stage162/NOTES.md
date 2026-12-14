# Stage 162: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 11510–11620 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 162: does a code that lost a factor's own part miss that factor's change between two visits? (longitudinal step 0, synthetic; no training; rules written 8 Dec about 15:45, before any of its code and before any result; the user asked to "continue the longitudinal work planning", then said "Yes, rules and build" to `LONGITUDINAL_PROPOSAL.md`'s step 0)

- **Why.** The paper's diagnosis is cross-sectional. A matched-width code can lose a factor's own part and still read
  the factor's value through its causes (burden .73 from its causes alone, section 3). Over time the cost should show:
  when only the own part changes, such a code should see no change. The longitudinal ADNI steps (proposal, steps 1–2)
  need the user's LONI download; this stage needs nothing but the PC.
- **The second visit.** The main bank's 1,000 test subjects (`bank_causal_nofield_fixedpos`; t1_04, causal, field
  off, gain on, lesion fixed), re-rendered through `render_pseudo_mri` and `normalize_views` with `bank.py`'s patches
  and the training split's fixed reference. Each arm is a bank folder (`causal/stage162/banks/{R,I,P}`) with test
  arrays only.
  - **R, re-scan:** the same latents.
  - **I, own-part change:** each of the seven factors moved by its own δ_k. Parents and children are left as they
    were, so each factor's change is a change of its own part only.
  - **P, propagated (described):** δ_k added to each factor's own term, z'_k = f_k(z'_parents) + (z_k − f_k(z_parents))
    + δ_k, in the SCM's order (`own_variation.scm_settings`).
  - **In every arm:** each view's style (z_style) is drawn anew from N(0, 1), and the noise is drawn anew. The
    deformation, fissure and lesion-placement latents are the subject's own.
  - **δ_k = 0.5 · SD_k · ε, with ε ~ N(0, 1) truncated to |ε| ≤ 2.** SD_k is factor k's SD over the 2,000 training
    subjects. δ_k is independent across factors and subjects. Arms I and P share each subject's δ and style.
  - **Seeds:** numpy streams keyed by (162, subject, purpose). Each noise seed is checked against every test subject's
    own sample seed, so no visit-2 noise repeats a visit-1 draw.
  - **Dropped:** a subject whose visit 2 has no room for the lesion. Counted per arm.
  - **Residuals** come from the main bank's population mask, PCA basis (16 directions) and scale, through a new
    `residual_bank.py --frozen-from BANK`. Nothing is fitted on visit 2.
- **Codes** (the main bank's checkpoints on the PC, stored gauge as in stages 95–97; nothing trained):
  - **C10:** stage 97's 10-unit codes, seeds 66–75.
  - **K7:** their 7-unit charts.
    - Refitted by `chart_check.py`'s procedure: shared variates with seed 0, five restarts with seeds 0–4, and the
      lowest held-out loss kept.
    - The fit uses the parent's training codes, then applies the chart to visit 1 and to the three arms.
    - Reproduction of stage 97's saved charts (`s97_c10_f97_sN_u7`) is reported: correlation per unit on the test
      subjects.
    - A refit below .999 is a new draw of the same procedure. It is used and labelled as such; its labels are read
      afresh, as for every code.
  - **M8:** stage 95's 15 8-unit codes trained directly: PC seeds 42, 2–5 and A100 seeds 6–15. Stage 95 recorded 8
    holders and 7 failures by the linear rule.
  - **AE:** stage 123's autoencoders, 8 units (seeds 6–15) and 10 units (seeds 66–75).
  - **Twins (the floor, described):** untrained C10 s66 and M8 s6, calibrated as `causal_bundle.py --untrained`.
  - Training and visit-1 test codes come from each run's `causal/pool` export (stored gauge). Visit 2 is encoded the
    same way, through `warm.features`.
- **Labels, read on visit-1 test codes and saved before any visit-2 code is read** (each view):
  - **The readout** is stage 96's kernel readout (RBF kernel ridge on its grid, inner 3-fold, outer 5-fold
    `own_directions.FOLDS`). It predicts the seven own parts (`causal_bundle.own_noise`) and, separately, the seven
    raw values, all standardized. Per-factor R² = 1 − SSE/SST.
  - **Complete:** stage 96's kernel verdict from the same predictions. The own parts' spectrum last value and the
    ventricle–burden worst direction must both be at least .40 in both views.
  - **Check:** for the M8 codes, stage 96 already recorded these two measures (`causal/stage96/a.json`). Mismatches
    beyond .02 are reported. If a verdict flips, the stage stops.
  - **A silent loss** of factor k in a view: k has causes (ventricle, burden, thickness, temporal, sulcal), its own
    part reads under .40, and its raw value reads at least .60.
- **Readouts.**
  - **f_k** is RBF kernel ridge from one view's code to the seven raw values. Codes are standardized, and targets
    standardized, on the 2,000 training subjects. The penalty and width are chosen jointly on the grid by 3-fold CV on
    those subjects.
  - f_k is applied unchanged to the test subjects at visit 1 and at visit 2: Δ̂_k = f_k(visit 2) − f_k(visit 1).
  - **R²_change(k)** is the squared Pearson correlation of Δ̂_k with δ_k over arm I's kept subjects. It is read within
    each view (T1 to T1, FLAIR to FLAIR). Nothing is fitted on test subjects.
  - **Re-identification:** `code_audit.set_top1` (cosine, each view standardized over the set, both directions
    averaged).
- **Rules.**
  - **L0, the gate (stop if any part fails):**
    - (a) Arm R first re-renders visit 1 from the stored latents. Every voxel of all 1,000 subjects must match the
      stored bank to within two float16 steps.
    - (b) At most 3% of subjects are dropped in each arm.
    - (c) On a re-scan, the T1 code against the FLAIR code at visit 1 must be the same retrieval problem as the two
      views at one visit: the same anatomy, independent style and noise.
      - Per trained code, compare set_top1(T1 at R, FLAIR at 1), and set_top1(FLAIR at R, T1 at 1), against
        set_top1(T1 at 1, FLAIR at 1).
      - The median difference over codes must lie within ±.01 in both comparisons, and at most 3 of the comparisons
        may lie beyond ±.05.
  - **L1, complete codes see every change.**
    - Applies to codes and charts complete by the labels, of any family.
    - Works if at least 80% of them reach R²_change of at least .30 for all seven factors in both views. Fails at
      60% or fewer.
  - **L2, the diagnosis over time.**
    - A silent loss (code, factor k, view) misses the change if its R²_change(k) is at most half the median
      R²_change(k) of the complete codes in that view.
    - Works if at least 80% of silent losses miss the change. Fails under 50%.
    - Unresolved between those, and with fewer than 5 silent losses (then described).
  - **L3, the own part predicts the change; the raw value does not.**
    - Over trained codes × the five factors with causes × two views, compute Spearman ρ_own (R²_change against
      own-part R²) and ρ_raw (R²_change against raw R²).
    - Works if ρ_own − ρ_raw is at least .20 and its 95% bootstrap interval (2,000 resamples of codes) lies above 0.
    - Fails if the difference is 0 or less. Otherwise unresolved.
- **Described only:**
  - the autoencoders against the contrastive codes; the twins;
  - arm P, with both δ_k and the total change Δz_k as targets;
  - the cross-view change, f_k^T1(T1 at 2) − f_k^FLAIR(FLAIR at 1);
  - the false change: in arm I, the R² of Δ̂_k on the other six factors' δ (least squares);
  - the slope of Δ̂_k on δ_k;
  - a direct kernel R² of δ_k from both visits' codes (5-fold within the 1,000);
  - results for |ε| under and over 1;
  - burden's image ceiling: the squared correlation of the lesion volume's change with δ_burden. Subjects within 10
    voxels of the 128-voxel cap are also reported separately;
  - in arm R: within-view re-identification, and each factor's retest SD (f_k at R minus at 1) against its
    between-subject SD.
- **Expectation** (confidence moderate):
  - L0 passes.
  - L1 works.
  - L2 works. The silent losses should be burden's, in M8's failures and in the autoencoders (stage 123: they miss
    burden's own part).
  - L3 works. The false change should be largest for burden when the ventricles move.
- **What follows:**
  - If L2 and L3 work, the diagnosis has a downstream cost that one time point cannot show: a code that reads a factor
    well can miss every change in it. That is one figure for the paper (R²_change against own-part R², one point per
    code and factor).
  - If L1 fails, completeness does not guarantee that changes are seen, and that is reported as a limit of the
    method.
- **Where:** `causal/stage162/longitudinal.py` (render, residual, encode, charts, labels, readout, summary), its tests,
  and `run.sh`. Heavy steps run one at a time, after the PC's load falls.


#### Stage 162 run log (10 Dec)

- **Run started 10 Dec 11:49** (`run.sh`, log `run.log`). The unit tests passed (12 of 12; `test.txt`).
- **Visit 2 rendered and encoded.**
  - Replay 1,000 of 1,000.
  - Dropped: R 0, I 8, P 6, all under 3%. So L0 (a) and (b) pass.
  - Visit-1 codes through this path equal the export (max difference 0).
  - All ten 7-unit chart refits reproduce stage 97's saved charts (minimum correlation per unit 1.0000).
- **Labels written 12:29–12:38, before any visit-2 code was read** (`labels.json`).
  - Stage 96's two kernel measures are reproduced for all 15 M8 codes (largest gap 3e-9), with no verdict flips.
  - 29 codes are complete: C10 10 of 10, K7 10 of 10, M8 9 of 15, autoencoders 0 of 20.
  - Silent losses:
    - every autoencoder, mostly burden (T1) and ventricle and thickness (FLAIR);
    - M8 s42, s7 and s9, burden in both views;
    - M8 s14, burden in T1.
- **12:38: the first readout stopped before computing anything.** Dropped subjects have empty images, and their
  visit-2 codes are NaN.
  - Fixed by filling those rows with the subject's visit-1 code before the readout predicts.
  - The rows were already excluded from every statistic, so no rule changes. No visit-2 result had been read.
  - Readout and summary rerun from 12:39.

#### Stage 162 read (10 Dec about 13:05; `summary.txt`, `readout.json`)

- **L0 passes.** Replay 1,000 of 1,000. Dropped: R 0, I 8, P 6. Re-scan cross-view retrieval sits within .002 of
  same-visit retrieval (median), with no code beyond .05.
- **L1 is unresolved.** 22 of 29 complete codes (76%) see every change at .30 or more. The seven misses are all
  sulcal in T1 (.25–.29): five K7 charts, and M8 s15 and s2.
- **L2 works by the rule, but only through the autoencoders.** 71 of 78 silent losses miss the change, and all 71
  are autoencoders.
  - The autoencoders keep none of burden's own part (own R² about 0), yet read burden's value at .57–.67. They see
    none of its change (R²_change .00).
  - They report a false burden change when other factors move (R² .39–.43 in T1, against .02–.03 for the
    contrastive codes).
  - The seven contrastive silent losses (M8 s14, s42, s7 and s9; burden) sit just under the line, with own R²
    .34–.41. They all see burden's change (.28–.40, against the complete codes' median .40–.45).
- **L3 fails.** ρ_own .93 and ρ_raw .95, a gap of −.02 [−.05, .01]. On this set of codes, the own-part reading and
  the raw reading rank the codes' change visibility equally well.
- **Described.**
  - Burden's change is hard for every code. Complete codes reach .40–.45, while the image itself reaches .81 (.92
    away from the lesion cap; 160 subjects lie within 10 voxels of it).
  - Untrained twins see nothing (≤ .07).
  - Retest SD on a re-scan is about a quarter of the between-subject SD for every family.
- **In short:** a code sees a factor's change about as well as it keeps the factor's own part. With none of it (the
  autoencoders), the change is invisible and is mistaken for a change in its causes. The matched-width contrastive
  failures here are near the line, not lost, so they show little longitudinal cost. The claim that the own part
  predicts change better than the raw value (L3) is not supported on these codes.
