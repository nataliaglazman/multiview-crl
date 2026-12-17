# Stage 239: rules and readings

Claimed 16 Dec 15:22 by multiview-crl (session 774476b4). On 16 Dec stage 221's width rule failed a positive control:
it read simulated codes with 4, 8 or 16 shared latents "wider than 8" at ADNI's sizes (stage 221's post-hoc section).
The user said "we need the width to satisfy the theory of yao": Yao et al.'s theorem makes a contrastive code a one-to-one
function of the shared content only when the code's width equals the content's dimension. Calibrated TwoNN (stages
107–108, 113, 114, 127) is the one width estimator here that was checked at ADNI's sample size and noise and reads the
synthetic banks' widths correctly. The user said "yes" to writing these rules.

### Stage 239: each box's shared width by calibrated TwoNN (rules written 16 Dec 15:24, before any code or result)

- **Question.** For each of the 256 boxes, what is the dimension of what the T1 and FLAIR box codes share, read by
  calibrated TwoNN on stage 218's 160,000-step codes (32 units, seeds 42, 1 and 2)? And can the estimator see small
  widths at the boxes' noise level at all?
- **Raw measures per box and seed** (stage 107's protocol, `width_estimators.py` unchanged):
  - Each view's 32 units are standardized on the training split's rows (1,121 subjects).
  - Over all bank subjects (1,552), m is the views' mean and e half their difference.
  - Measured: TwoNN on m; Levina–Bickel on m (described); the noise ratio r (trace of e's covariance over m's); TwoNN
    on a half, a quarter and an eighth of the subjects (stage 107's `noise_checks`, described).
  - These are per-box aggregates. No subject-level value leaves the cluster.
- **Calibration** (on the PC, numpy only, no ADNI data). Stage 108's synthetic codes (`twonn_calibration.codes`: D
  latents through 32 random sine features, each view with its own noise at a set noise ratio) at the bank's sizes
  (n 1,552, standardized on the first 1,121):
  - laws uniform and Gaussian, phase sd .75 and 1.5 (stage 108's four law–phase conditions);
  - true widths D = 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24;
  - noise ratios .005, .01, .02, .04, .08, .16, .32 (doubling), 10 draws per cell.
  - Each condition's mean TwoNN against D at a box's noise ratio is interpolated between the two nearest ratios on a
    log scale. The box's raw TwoNN maps to the D where that curve reaches it (stage 108's `inverse`). **K_b is the
    median of those D over the four conditions**, and their range is described as the calibration's spread.
  - A box whose r lies outside .005–.32 is reported as off-grid and gets no K_b.
  - **The reach** at a noise ratio is the smallest D at which the median curve's rise to the next D falls below .3
    TwoNN per unit of D. Past it TwoNN no longer sees added width.
- **Positive control** (on the PC, before any ADNI read). This tells where to trust K_b.
  - In-family: fresh draws of the calibration's own codes (other seeds).
  - Out-of-family: stage 221's post-hoc worlds (`posthoc221_world.py`: k latents through a random two-layer tanh map,
    the same for both views, plus each view's noise), with k = 2, 4, 8, 12, 16 and curvature 1, 2 and 4. Noise is set
    to give ratios across the grid, at the bank's sizes, with 5 draws each.
  - A noise band (between two neighbouring grid ratios) is **trusted** when, in both families, K_b recovers k within
    ±1 for k ≤ 8 and within ±25% for k > 8 in at least 80% of the control codes in that band. A box in an untrusted band
    is "unmeasured".
- **Rules.**
  - Per box, K_b is **measured** when its band is trusted, K_b is below the reach, and its three seeds' K_b lie within
    2 of each other. The box's width is then the median of the three.
  - Per box, K_b is **at the reach** when trusted and seed-consistent but at or above the reach. Its width may exceed
    what 32 units hold, so a wider box code would decide it.
  - **R239**:
    - **"per-box widths measured"** when at least half the boxes are measured;
    - **"partly measured"** when 10–50% are;
    - **"unmeasured"** when fewer than 10% are, including when no band at the boxes' noise level is trusted.
- **Described:**
  - the width map (distribution; the boxes stage 221 names for VENT, MTL and DGM; boxes 214, 224, 085);
  - each box's noise ratio and raw TwoNN;
  - Levina–Bickel beside TwoNN, and the subset signature (stage 108: the main bank falls at an eighth, ADNI's
    whole-brain codes rose at a quarter);
  - the calibration's spread over conditions;
  - for comparison, stage 221's (withdrawn) shared counts.
- **What follows.** Measured widths let a later stage build each box's code at its own width (trained at that width
  or charted down from the 32-unit code), as Yao's theorem asks. Boxes at the reach need a 64-unit box code first.
  Unmeasured boxes have no width at this sample size with the tools we have.
- **Expectation (before results), low confidence: "partly measured" or "unmeasured".** On stage 221's simulated worlds,
  raw TwoNN put 4, 8 and 16 latents in order, but 4 and 8 read only .5 apart (8.6 and 9.1 at noise ratio .043), so
  small widths may not separate out of family. Noise pushes TwoNN up.
- **Limits.**
  - The calibration's codes are sine features. A box's true structure is neither sine nor tanh, so the control
    bounds the error only for codes like these.
  - TwoNN needs the code to hold all of the shared content. The whole-brain codes needed far more units than their
    width before TwoNN levelled off (about 11 at 32 units, about 17 from 256).
- **Cost:** the calibration and control run on the PC (CPU, under an hour). The ADNI measures are one short CPU job
  on Run:ai.

#### Amendment (16 Dec 15:45, at build, before any ADNI read): full-scale TwoNN cannot read small widths; the estimator becomes GRIDE at a larger scale

- **What the build found** (stand-ins and simulated codes only). On the test's reduced calibration (3 draws), TwoNN
  at full scale is not monotone in D. At nominal noise .01 (uniform, phase .75) it reads 13.4 / 10.0 / 8.1 / 7.0 /
  7.2 / 8.2 at D = 1, 2, 3, 4, 6, 8. With few latents the 1,552 subjects lie densely on a low-dimensional surface,
  so even small view noise is larger than a subject's distance to its nearest neighbours, and TwoNN, which looks only
  at the two nearest, reads the noise's dimension. The measured noise ratio (after standardizing) also runs far above
  the nominal one when D is small (.10 at D = 1 against nominal .01), because many sine features of few latents are
  nearly flat and become mostly noise once standardized. So the written mapping (nominal ratios, first crossing of a
  curve) cannot invert, and the pooled 80% trust rule could pass a band in which k = 2 always fails (4 of 5 widths).
- **A quick check** (`gride_check.py` in the scratchpad, in-family codes and stage 221's tanh worlds, 2 draws each).
  GRIDE (Denti et al. 2022: the maximum-likelihood dimension from each subject's ratio of distances to its 2n1-th and
  n1-th neighbours; TwoNN is n1 = 1) at larger scales puts k = 2, 4, 8, 16 in order at every noise level tried. At
  n1 = 32: measured noise about .01–.02 reads 2.5 / 4.2 / 9.2 / 14.0 in-family and 2.4 / 4.4 / 7.7 / 10.6 in the tanh
  worlds; about .05–.09 reads 3.9 / 4.8 / 9.5 / 14.4 and 3.3 / 4.9 / 8.3 / 10.8; about .10–.15 reads 5.6 / 5.5 /
  10.6 / 14.8 and 5.0 / 6.0 / 8.8 / 11.3. Full-scale TwoNN read 9–16 for 2 latents at the same noise.
- **Changes** (everything else stands):
  1. The estimator in every rule is GRIDE at n1 = 32 (n2 = 64) on m, in place of TwoNN. TwoNN, Levina–Bickel and
     GRIDE at n1 = 1, 2, 4, 8, 16, 64 (each box's profile over scales) are described.
  2. The calibration is indexed by the measured noise ratio. Per condition and D, each nominal ratio's mean GRIDE sits
     at that cell's mean measured ratio, and a box's curve at its measured r interpolates linearly in log r between
     the two cells that bracket it. Nominal ratios .00125, .0025, .005, .01, .02, .04, .08, .16, .32. A box needs
     every D bracketed in all four conditions; otherwise it is off the grid (unmeasured). K inverts the curve over
     D: the first D where the curve reaches the box's GRIDE, as before.
  3. Bands are between neighbouring ratios from .005 to .32 (six bands). A box or control code belongs to the band its
     measured r falls in.
  4. Trust is judged per width. A band is trusted when, in each family, every control width k has at least 5 codes
     in the band and at least 80% of them recover k (within ±1 for k ≤ 8, within 25% above 8).
  5. The control's codes are drawn at the grid's ratios from .005 and at the bands' middles (13 target ratios), 3
     draws per condition (in-family) or curvature (out-of-family) and ratio, so every band can hold every width.
- The reach (.3 per unit of D), the seed rule (within 2), the calls and R239's thresholds are unchanged.
- **The expectation changes** (before results, low confidence): GRIDE's widths will likely be trusted only in the low
  noise bands, so "partly measured" if the boxes' noise ratios are below about .05 and "unmeasured" above.
- *Changed 16 Dec 15:48 (the test, stand-ins only):* with one latent the measured noise ratio runs 7 to 10 times the nominal
  one (nominal .01 measured .068–.102 across the four conditions), so a box at measured .02 was not bracketed by D = 1's cells and fell
  off the grid. The nominal ratios now start at .0003125: .0003125, .000625, .00125, .0025, .005, .01, .02, .04, .08,
  .16, .32.

#### Build paused (16 Dec 15:52, before any ADNI read): the calibrated design cannot invert at the smallest widths

- **The test failed again after the grid was extended.** The 2-latent stand-in box read "below" in two seeds and fell
  off the grid in the third. The table shows why: per-unit standardizing turns stage 108's nearly flat sine features
  into full-size noise dimensions, so with one latent the measured noise ratio never falls below about .02–.03, and at
  a matched measured ratio GRIDE at n1 = 32 reads higher for one latent than for two (about 4 against 3 at r = .03).
  The curve over D is not monotone at its bottom, whatever the noise index.
- **Scaling each view by one number** (centred per unit, divided by the view's overall spread) instead of per unit
  (`global_check.py`, scratchpad): the measured ratio equals the nominal one, and GRIDE at n1 = 32 rises with D from
  2 to 8 in both families at every noise level (2 latents 2.1–2.7, 4 latents 3.7–5.0, 8 latents 6.4–9.8 at r up to
  .02). One latent still reads high (3.6 at .005, 10.1 at .08): a one-dimensional curve with 1,552 subjects is so
  dense that noise dominates even its 64th neighbour. That is the noise floor, not the standardizing.
- **GRIDE across scales up to n1 = 256** (`plateau_check.py`, scratchpad; both families, two draws): the estimate
  falls with scale and stops falling near the true width for small widths: 1 latent 1.1–1.7, 2 latents 1.9–3.4,
  4 latents 3.3–6.8 (noise .01–.10). For 8 latents it keeps falling with scale (curvature) and reads 5–10 by family.
- **So** a monotone calibration curve cannot map one GRIDE value to a width at the smallest widths, and the per-box
  width is resolvable to about ±1 only up to about 4, roughly above. Stage 239 waits for the user's choice of
  design; the rules above (15:24, 15:45, 15:48) are not run.

#### Amendment 16 Dec 16:20 (before any ADNI read; the user chose "Scale-curve redesign"): each box's width from its GRIDE curve across scales

**Why.** One GRIDE value cannot be mapped to a width at the smallest widths (15:52 above). A scratch simulation
(`profile_check.py` in the session's scratchpad; synthetic codes only; three noise ratios .01, .04, .10; three
reference and two test draws per condition and width) tried the replacement: each code's GRIDE at n1 = 1, 2, 4, ...,
256 after scaling each view by one number, read as the width of the nearest reference curve. With references from the
other family only (stage 108's sine codes read against stage 221's tanh worlds, and back), widths 1–5 were read within
1 in every test code at all three noise ratios, width 6 in 67–88%, width 8 in 17–75%; widths 10–16 depended on the
family. With references from both families every width from 1 to 16 was read within 1 (or 25% above 8) in all but a
few codes. An unseen family's nearest reference curve was 5–10 times farther away than a seen family's.

**The rule from here.** It replaces the 15:24 rule's measure, calibration, mapping, trust, reach and calls (and the
15:45 and 15:48 changes to them). The bands (.005–.32), the seed rule (within 2), the recovery tolerance (within 1 up
to 8, within 25% above) and R239's thresholds stay.
1. *Scaling.* Each view centred per unit and divided by its overall spread (the square root of its summed unit
   variances) on the 1,121 fitting rows, not unit by unit; m (the views' mean), e (half their difference) and the noise
   ratio r (trace of e's covariance over m's) over all 1,552 rows, as before.
2. *The measure.* GRIDE on m at n1 = 1, 2, 4, 8, 16, 32, 64, 128 and 256 (n2 = 2 n1): the code's curve.
3. *References.* Stage 108's sine codes in its four law–phase conditions and stage 221's tanh worlds at curvatures 1,
   2 and 4 (seven conditions), at the bank's sizes, widths D 1–6, 8, 10, 12, 14, 16, 20, 24, nominal ratios .0025 to
   .64 (doubling), 5 draws a cell. Per condition and D, the mean log curve and mean measured r at each ratio; at a
   code's r, interpolated linearly in log r between the two ratios that bracket it. Off the grid if r is outside .005–.32 or
   any condition and D fails to bracket it.
4. *Width.* A code's width K is the D of the nearest reference curve (mean squared difference of the log curves over
   the nine scales) among all seven conditions.
5. *Trust per width.* A control of fresh codes at every grid width in both families, at 13 target ratios (the band
   edges and their log midpoints), 3 draws per condition, each read against the other family's references only (the
   stand-in for ADNI, whose generator is in neither family). In each band, the trusted range runs from width 1 up to
   the first width that, in either family, has fewer than 5 codes there or is recovered in fewer than 80%.
6. *Fit.* A box seed's curve fits when its distance to the nearest reference is at most the 95th percentile of the
   control codes' nearest distances in its band (each read against the other family, as in 5).
7. *Calls.* Measured (width = the seeds' median K): every seed on the grid and fitting, every K within its band's
   trusted range, the seeds within 2. Wider than the trusted range: every seed on the grid and fitting, every K above
   its band's trusted range. Unmeasured otherwise, by reason (off the grid; no reference fits; seeds disagree; seeds
   straddle the trusted range).
8. *R239* on the measured share as before (at least 50% "per-box widths measured", 10–50% "partly", under 10%
   "unmeasured"), with the counts of each call and the measured widths' quartiles described.

**Expectation.** If most boxes' noise ratios are at most about .1 and their curves fit, most boxes are measured, at a
few units each; with more noise, or curves unlike any reference, partly or unmeasured. The whole-brain width (≈17)
is not read here.

#### Built and submitted (16 Dec 16:28): the 16:20 rule's code, test, calibration and the cluster measure

- **Files** (sha256, first 12): `twonn239.py` 8ab1b9025b65 (rewritten for the 16:20 rule; the earlier version never
  ran on ADNI), `test_twonn239.py` a7d99f5eb873, `job_measure239.sh` 21a0c20b74ce, `submit_s239.sh` 82b9465a38d4,
  `wait_s239.sh` 3bbc807b9015. The scratch checks cited above (`twonn_check.py`, `gride_check.py`,
  `global_check.py`, `plateau_check.py`, `profile_check.py` with its log and synthetic results) are kept in
  `build_checks/`.
- **Decided at build** (before any ADNI read; in the script's docstring): a band where width 1 already fails trusts no
  width and makes its boxes unmeasured ("no width trusted in the band"), not "wider than the trusted range"; ties
  between reference curves go to the first condition and the smaller width; the read refuses measures whose sizes or
  scales differ from the calibration's.
- **`test_twonn239.py` passes** (`test_twonn239.log`):
  - the mapping on a made-up table: each reference curve reads its own width on and between grid ratios; one family's
    curves when asked; off the grid outside the bands and where a width's ratios miss r;
  - trust: the range stops at the first width that fails in either family (share .6, or 4 codes); none when width 1
    fails or a band is empty; the fit threshold is the 95th percentile;
  - all seven calls and R239's thresholds;
  - end to end on a reduced grid (two conditions, widths 1–8, two bands): boxes holding 1, 2 and 4 shared latents read
    1, 2 and 4 in every seed and are measured; two unrelated views fall off the grid.
- The job's command line, run on the test's stand-in exports, gives the test's measures (curves identical, noise
  ratios within 2e-16).
- **Calibration** (`run/calibration.json`, synthetic only) started 16:24 on the PC: 4,095 reference and 3,549 control
  codes.
- **Measure** submitted 16:27 (the job's log: started 16:27:15; "16:28" first written here was the time of
  writing) as burden-s239 (one CPU job; the user's choice included it); `wait_s239.sh` copies back
  `meas.json` (per box and seed: the noise ratio and nine GRIDE values) and the log. The read runs on the PC once both
  are in.

#### Results (16 Dec 16:35): R239 unmeasured (7% of 256 boxes measured)

- **Measure.** burden-s239 ran 16:27:15–16:27:36 on the cluster; `meas.json` (per box and seed: the noise ratio and nine
  GRIDE values; no subject ID) and the log copied back 16:32 (`run/meas.json`, `run/logs/stage239.log`). The boxes'
  noise ratios: median .138 (5th–95th percentile .104–.258); 4 boxes above .32 in every seed.
- **Calibration** (`run/calibration.json`, PC, synthetic, finished 16:29). Read against the other family only, widths
  1–5 were recovered in 96–100% of the control codes in every band (.005–.32), width 6 in 53–88%, width 8 in 13–69%.
  Trusted range: up to width 5 in bands .005–.01 and .04–.32, up to 6 in .01–.04. Fit thresholds .013–.037. (Read
  against both families, as a description: widths 1–6 recovered in 98–100%, wider ones in 79–100%.)
- **Calls** (`run/read.json`, `run/summary.txt`), as the 16:20 rule: 18 measured (7%), 169 wider than the trusted
  range (66%), 69 unmeasured (61 fit no reference, 4 off the grid, 4 with seeds straddling the trusted range).
  **VERDICT R239: unmeasured.**
- Described, not rules:
  - The 169 wider boxes: per-box median K 8 / 10 / 12 (quartiles; per-seed K 6–16); the seeds within 2 in 149 of them;
    their curves fit (distance at most .85 of the threshold, median .16).
  - The 18 measured boxes read 4 (7 boxes) or 5 (11): boxes 27, 28, 32, 53, 63, 64, 67, 76, 77, 83, 107, 121, 137,
    139, 148, 194, 238, 250. Their noise is higher (median .197) and their fit weak (median .53 of the threshold, up
    to .99); their curves lie between the wider boxes' and the unfitted boxes'.
  - The 61 unfitted boxes: noise median .184; curves low at every scale (median 10.8 at n1 = 1 to 5.8 at 256); their
    nearest references are widths 3–5, at a median 5 times the threshold distance.
  - Every box's curve starts below every reference at the smallest scale (median 12.1 at n1 = 1, against 13–21 for
    the references at noise .16) and rises from n1 = 1 to 2, which no reference does: the disagreement between a box's
    T1 and FLAIR codes is not the references' even noise over 32 units. At large scales the wider boxes' median curve
    (8.4 and 7.0 at n1 = 128 and 256) lies on the references of widths 8–12.
  - Boxes 085, 214 and 224: wider than the trusted range (K 10, 10, 12; 10, 10, 10; 8, 8, 8).
- **Reading.** At 1,552 subjects and the boxes' noise, two thirds of the per-box T1–FLAIR codes read wider than the
  widest width this method can confirm (5, or 6), and no box reads 1–3. The width Yao's theorem asks for cannot be
  measured per box here. The evidence is against a small per-box width (below about 6), not for any particular larger
  one; the 18 boxes that read 4–5 rest on weak fits.

#### Post hoc, described (16 Dec 18:04; the user asked whether more subjects, from 1 mm images or /nfs/project/AMIGO, would help): more subjects do not widen what can be read

- `build_checks/nscale_check.py` (synthetic only; log beside it): the 16:20 rule's trust test (each control code read
  against the other family's references) at the boxes' typical noise ratio (.14), widths 2–16, for 1,552, 3,104,
  6,208 and 12,416 subjects, the GRIDE scales growing with n (powers of 2 up to 256 n / 1552); 3 reference and 2
  control draws per condition and width (6–8 control codes per cell, so shares are coarse).
- Recovered (sine / tanh): width 2 1.00 / 1.00 at every n; width 4 .88 / .83, 1.00 / .33, 1.00 / .83, .88 / .83; width 6
  .62 / .00, .62 / .33, .75 / .33, 1.00 / .00; width 8 .50 / .50, .50 / .67, .62 / .50, .38 / .67; width 12 .38 / .67,
  .25 / .67, .25 / .67, .25 / .67 (n from 1,552 to 12,416). Width 16 read 1.00 throughout only because 16 was the
  widest reference here.
- So up to eight times the subjects leave widths 6 and above unreadable: the two families draw different curves for
  the same width at this noise, a bias that more subjects do not remove.
- AMIGO (`/nfs/project/AMIGO` on the cluster; looked at 16 Dec with the user's word, counts only): T1 and FLAIR for
  about 3,600 more people (812 ADNI people not in our bank, up to ~600 more unmatched ADNI3 people, SABRE 769, PPMI
  651, ALFA 564, EPAD 456, PREVENT-AD 232, POPPY 81, WMH 60); UK Biobank there is T1 only.
