# Stage 107: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 4593–4779 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 107: a width estimate that does not follow the code's width (no training; rules written 2 Dec about 09:15, before any of its results; the user asked for it)

- **Why.** Counting the directions both views share follows the trained width even where |C| = 7 (stage 106 A0). Stage
  90's chart reading climbs from parents wider than about 2.3 × |C|. A trustworthy estimate must have four properties:
  - non-linear, so that curved storage of the content does not count as extra width;
  - cross-view, so that one view's noise cannot pass for content;
  - judged on total shared information, not on the single worst direction;
  - proven where |C| is known, at every trained width, before it is read on ADNI.
- **Data** (no training; nothing new on the GPU).
  - **Main bank** (|C| = 7): stage 106 A0's 33 codes (eight 8-unit holders; ten 10-unit codes, s66–75; five each at
    16, 24 and 32 units, s76–80). They come from their `causal/pool/` exports: codes of the 2,000 training and 1,000
    test subjects, and the test subjects' latents.
  - **ADNI's sizes are matched.** Fitting uses 1,016 random training subjects and reading uses 396 random test
    subjects (seed 0), as on ADNI (stage 106's same-visit split). Where an estimator needs no fitting it uses both
    sets together (1,412). The full sizes (2,000 / 1,000) are described.
  - **Drawn bank** (|C| = 10; supporting): the 19 code-batch codes at 12, 13, 14 and 16 units that have pool exports.
  - Each view's code is standardized on the fitting subjects. m is the two views' mean per subject and e is half
    their difference.
- **Estimators.**
  - **E1, cross-view bottleneck.**
    - For k = 1 … K (K = min(width, 24)), one MLP squeezes a view's code into k numbers and a second MLP predicts
      the other view's code from them. Each MLP has two hidden layers of 64 (SiLU) and is trained by full-batch Adam
      on the fitting subjects, both directions. Two restarts; the lower training loss is kept.
    - A reading subject's error is its squared error summed over units, averaged over the two directions.
    - The reading is the smallest k whose mean error exceeds the best k's by no more than 1.96 paired-bootstrap
      standard errors (1,000 draws over reading subjects).
  - **E2, local cross-view PCA.**
    - For each subject, take its nearest 5% of subjects in m. D is the local covariance of m minus the local
      covariance of e: an estimate of the shared variation's own local covariance.
    - The local dimension counts D's eigenvalues larger than the size of its most negative one. Noise can push D
      negative; shared variation cannot.
    - The reading is the median local dimension. Described: 2.5%, 10% and 20% neighbourhoods.
  - **E3, intrinsic-dimension baselines** on m: TwoNN (maximum likelihood) and Levina–Bickel (10–20 neighbours,
    MacKay–Ghahramani average).
- **Premise check P0** (described, not a gate).
  - Main bank, 16–32 units: on the 1,000 test subjects (5-fold, kernel ridge with stage 96's grid), predict each
    view's code from (a) the 7 true factors and (b) the other view's code.
  - (a) at least (b) less .02 means the shared content lies within the 7 factors. (a) below that is ambiguous: extra
    shared content, or a regressor that cannot learn the curved map from 7 numbers while (b) is nearly the
    identity.
  - Negative control: the codes read latents 3 and 4, which the renderer does not use, at R2 under .05.
- **Rules.**
  - **R1, which estimators are trusted (main bank).** Each estimator's median reading over seeds at each width (8,
    10, 16, 24, 32 units).
    - Trusted if every median is 6–8 and the 32-unit median is within 1 of the 10-unit median.
    - Fails if the 32-unit median is at least 3 above the 10-unit median, or any median lies outside 5–9.
    - Otherwise unresolved.
  - **R2, does a trusted estimator track |C|?** (drawn bank; supporting). The median over the 19 codes: 9–11
    tracks; 8 or below is stuck; otherwise unresolved.
    - Few drawn-bank codes hold every factor (0 of 19 by the linear hold rule), so a low reading can mean the codes
      lack content.
  - **R3, ADNI** (trusted estimators only; run later). The median reading over seeds at 16, 20, 24 (two seeds) and
    32 units.
    - Stable if the four medians span at most 2. ADNI's width is then the median over the eleven codes.
    - Climbs if the 32-unit median is at least 4 above the 16-unit one: no sharp width within reach.
    - Otherwise unresolved.
    - Same protocol as the bank: E1 fits on the 1,016 same-visit training subjects and reads on the 396 held out;
      E2 and E3 use all 1,412.
    - Where it runs (a cluster CPU job, or stage 105's PC copy of the codes) is the user's call.
- **Expectation** (confidence low throughout).
  - P0: (a) at least (b) less .02 in most codes; latents 3 and 4 under .05.
  - **E1 trusted,** reading 6–7. A weak factor may fall under the test at these sizes, so 6 is possible.
  - **E2 unresolved or fails.** At 5% neighbourhoods a 7-dimensional surface is not yet flat, so curvature adds
    dimensions at 24–32 units.
  - **E3 fails.** TwoNN and Levina–Bickel read 8–12 and climb with width, noise inflating them.
  - R2: E1 reads 8–10 on the drawn bank.
  - R3, if E1 is trusted: ADNI reads 9–14 and climbs mildly. A stable reading would be a surprise.
- **Runs.** On the PC, light CPU, only after stage 105's PC run finishes (that session asked for the CPUs). Files in
  `causal/stage107/`: `width_estimators.py` (tests in `test_width_estimators.py` on curved synthetic codes of known
  width) and `bank.sh`.
- **Change to E1, 2 Dec about 09:50, before any bank result** (only synthetic codes had been run).
  - **What.** A fifth of the fitting subjects is held back (seed 0). Each model trains up to 6,000 steps and is kept
    at the step with the lowest loss on them, checked every 100 steps. Of the two restarts, the one with the lower
    held-back loss is used. It replaces a fixed 2,000 steps and the choice by training loss.
  - **Why.** On synthetic codes a fixed length either undertrained strongly folded surfaces or overfitted gentle
    ones. Everything else, including R1–R3, is unchanged.
- **Synthetic checks before any bank result** (`curved_codes` in the tests: latents uniform on [−1, 1], embedded by
  random sine features, each view with its own noise; ADNI's sizes; E2 at 5%):

  | latents, units, curvature, noise | E1 | E2 | TwoNN | Levina–Bickel |
  |---|---|---|---|---|
  | 3, 12, gentle (scale .7), .05 | 3 | 5 | 5.1 | 3.6 |
  | 3, 12, folded (1.5), .05 | 9 | 9 | 3.7 | 3.2 |
  | 7, 16, moderate (1.0), .3 | 13 | 13 | 10.2 | 8.5 |
  | 7, 32, moderate (1.0), .3 | 14 | 19 | 10.7 | 9.1 |
  | 7, 32, gentle (.5), .3 | 8 | 7 | 15.1 | 11.7 |

  - E1 and E2 read the width only when the content lies on a gently curved surface. On folded or moderately curved
    ones, about 800 fitting subjects are too few for a k-unit bottleneck to learn the map, so units beyond the true
    width keep helping. TwoNN and Levina–Bickel are off in both directions, noise inflating them.
  - **Expectation revised, before any bank result:** E1 trusted only if the bank's codes are gently curved. The hold
    rule's linear readability (own parts at .40 or more) suggests moderate curvature, so E1 is now about even between
    trusted and fails. E2 as before (unresolved or fails), E3 fails.
- **Banks read 2 Dec about 10:05 (item 84)** (`causal/stage107/bank.json`, `summary.txt`; ran 09:24–09:57).
  - **R1: TwoNN is trusted; E1 and E2 fail; Levina–Bickel is unresolved.** Medians over seeds at 8 / 10 / 16 / 24 / 32
    units, ADNI's sizes:

    | estimator | 8 | 10 | 16 | 24 | 32 | R1 | every code |
    |---|---|---|---|---|---|---|---|
    | E1 bottleneck | 8 | 10 | 14 | 18 | 20 | fails | 8–23 |
    | E2 local PCA | 8 | 9 | 10 | 10 | 9 | fails (10 > 9) | 8–12 |
    | E3 TwoNN | 6.6 | 6.7 | 7.2 | 7.2 | 7.4 | **trusted** | 6.2–7.9 |
    | E3 Levina–Bickel | 5.6 | 5.5 | 6.0 | 6.2 | 6.3 | unresolved (under 6 at 8, 10) | 5.3–6.8 |

  - **R2: TwoNN tracks.** 9.2 over the 19 drawn-bank codes (|C| = 10; 8.4–9.7; 9.3 / 9.2 / 9.0 / 9.2 at 12 / 13 /
    14 / 16 units). Described: E1 and E2 read each drawn code's full width (12–16); Levina–Bickel 8.2–8.5.
  - **Full sizes** (2,000 / 1,000) give the same picture: TwoNN 6.6–7.5, E1 8 / 10 / 14 / 17 / 20.
  - **P0: ambiguous by its own note.** From the 7 factors the codes read .865–.927; from the other view .912–.962.
    So (a) is below (b) less .02 in all 15 codes, by .04–.05. Latents 3 and 4 read −.021 to .008: the codes carry
    nothing the renderer does not draw.
  - **Noise checks** (described; added after the bank results). The bank's views disagree by .006–.061 of their
    shared variation (trace of e's covariance over m's). TwoNN falls by .6–.9 from all 1,412 subjects to an eighth.
    That is its small-sample bias, so it is the reference for ADNI.
  - **Expectation.** E1 wrong (expected trusted, then about even; it follows the width). E2 right (fails). E3 wrong:
    TwoNN, expected to fail, is the one estimator trusted; Levina–Bickel is unresolved, not failing.
  - **Reading.**
    - The simplest estimator works where the clever ones fail. TwoNN uses only each subject's two nearest
      neighbours. At that scale the curved surface is flat, so curvature adds nothing. The bank's views agree so
      closely that noise does not inflate it either. It reads 7 from codes 8 to 32 units wide, and 9 where |C| = 10.
    - The bottleneck fails for the reason the synthetic checks showed: with about 800 fitting subjects, a narrow
      network cannot learn the curved map, so units up to the code's width keep helping. E2's neighbourhoods of 71
      subjects are not yet flat.
    - TwoNN's weakness is noise. ADNI's views agree less than the bank's, so its ADNI reading must carry the noise
      checks: a disagreement ratio well above the bank's, or a fall well beyond .6–.9 on an eighth of the subjects,
      marks inflation.
    - P0's gap of .04–.05 cannot be split between extra shared content and the regressor's limit. TwoNN's rise from
      6.6 at 8 units to 7.2–7.4 at 16–32 leaves room for at most a little.
  - **R3 next:** TwoNN on ADNI's eleven codes, with E2, Levina–Bickel and the noise checks described. It waits for
    the user's choice of where it runs.
- **R3, ADNI, read 2 Dec about 10:10 (item 84)** (`causal/stage107/adni/r3.json`, `summary.txt`; aggregates only,
  checked for IDs before the copy).
  - **How it ran.** The user chose the cluster's login node (no Run:ai, no data off the cluster). The login node has
    no numpy, so `causal/stage107/adni_purepy.py` uses the standard library only. On the PC it matches the numpy
    versions to six decimals (TwoNN, Levina–Bickel, noise ratio) and stage 106's subject selection exactly (4 tests
    in `test_adni_purepy.py`). It ran 10:05–10:06 at nice 10 on 1,412 same-visit subjects (fit 1,016, read 396).
  - E2 was not run on ADNI: it failed R1, and the login node has no linear algebra.
  - **R3 unresolved.** TwoNN medians at 16 / 20 / 24 / 32 units: 8.3 / 10.0 / 9.8 / 11.1. They span 2.8 (stable
    needs at most 2), and the 32-unit median is 2.8 above the 16-unit one (climbs needs 4).
    - Per code: 8.3–9.2 at 16 units, 8.9–10.3 at 20, 8.9–10.7 at 24, 10.3–11.6 at 32. Levina–Bickel is within
      about 1 of TwoNN in every code (8.0–11.8). On the bank it ran about 1 lower.
  - **Noise checks: no sign of inflation.** ADNI's views disagree by .018–.034 of their shared variation, inside the
    bank's range (.006–.061; .045–.061 for its 16–32-unit codes). On a half, a quarter or an eighth of the subjects
    ADNI's TwoNN does not fall; it rises by up to 1.3 at a quarter. The bank's fell .6–.9.
  - **Beside the other ADNI widths:**

    | parent width | TwoNN | anchor width (stage 105) | label-free chart reading (stage 90) |
    |---|---|---|---|
    | 16 | 8.3–9.2 | 8–9 | 9–10 |
    | 20 | 8.9–10.3 | 9–12 | 10–13 |
    | 24 | 8.9–10.7 | – | 14, 17 |
    | 32 | 10.3–11.6 | 12–15 | 19–23 |

  - **Expectation** (written for E1, the hoped-for estimator: ADNI reads 9–14 and climbs mildly): right in spirit
    for TwoNN, which reads 8–12 and rises mildly, though not by enough to count as climbing.
  - **Reading.**
    - On ADNI the one estimator validated on the banks reads about 8–11. It is not inflated by noise, and it agrees
      with the FreeSurfer anchor width at 16 and 20 units. It is half or less of what the label-free chart reads
      from the widest codes (19–23).
    - **(Withdrawn in part 2 Dec about 11:20, after stage 108: the rise of 2.8 stands; "no sharp edge" and what
      the subset rise points to are not shown. See the correction below.)** Unlike on the bank, it rises with the
      code's width: by 2.8 from 16 to 32 units, against 0.2 on the bank. So
      no sharp width appears. A wider code captures more of a shared content that has no sharp edge, and the
      TwoNN-on-subsets rise points the same way: more dimensions show at coarser scales.
    - **(Withdrawn in part 2 Dec about 11:20, after stage 108: "about 10" stands; "no sharp edge" is not shown. See
      the correction below.)** A defensible statement for the paper: ADNI's shared content has an intrinsic
      dimension of about 10 (8–12
      across codes 16 to 32 units wide). It rises modestly with the code's width, so it has no sharp edge. It sits
      near the anatomy's own width and far below the label-free reading from wide codes.
  - **Corrected 2 Dec about 11:20, after stage 108 (item 85; the paper-outline session's TwoNN calibration).** Three
    parts of the reading above change; the verdicts do not.
    - **"About 10" stands.** On bank-like synthetic codes, ADNI's medians correspond to true widths of 7.6 / 9.7 /
      9.5 / 10.8 at 16 / 20 / 24 / 32 units (9.6–13.2 at 32), so TwoNN is not reading ADNI low.
    - **The subset rise does not point to a soft edge** (withdrawn). Soft-edged synthetic contents fall on subsets
      in every condition (−2.0 to −0.3). Only strongly folded content rises, and only in 64-unit codes; at 32 units
      none rises by more than +0.36. What makes ADNI's codes rise on subsets is open.
    - **"No sharp edge" is not shown.** The code's width alone raises TwoNN: from 32 to 64 units by up to +1.1 at a
      true width of 12 and +1.1 to +2.2 at 16. So part of ADNI's rise of 2.8 from 16 to 32 units could be narrow
      codes squeezing a fixed content. A ceiling and growth are both open.
    - **The disagreement-ratio check is not diagnostic.** Random noise at ADNI's ratio (.025) inflates TwoNN far
      above the bank's reading, so most of both data sets' view disagreement is systematic: a smooth difference
      between the views' maps, which adds no dimension. The evidence against noise inflation is the subset check
      alone. Random noise makes TwoNN fall on subsets, and ADNI's does not.
    - **The paper statement becomes:** ADNI's shared content has an intrinsic dimension of about 10, about 11 from
      32-unit codes, near the anatomy's own width and far below the label-free reading from wide codes. Whether it
      levels off is open. Stage 108 gives the test: 48- and 64-unit ADNI codes, with thresholds that allow for the
      width effect. Training them is the user's call.

