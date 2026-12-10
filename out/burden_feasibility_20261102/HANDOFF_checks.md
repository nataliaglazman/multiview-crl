# Burden feasibility: the theory checks (section 5 of HANDOFF.md)

Moved verbatim from section 5 of `HANDOFF.md` on 10 Dec 2026 (lines 1165–2141 of `HANDOFF_archive_20261210.md`).
The theory's outline stays in section 5 of `HANDOFF.md`. New checks go at the end.

- **Spectral check S1** (a simulation on CPU, no images; predictions written 1 Dec about 11:20, before any run; the
  user asked for it). Code and results are in `spectral/`.
  - **Question.** Does a contrastive code of width d keep the cross-view functions that rank highest? If so, curves
    of factors the views share well push out a factor they share less well.
  - **The account.** For Gaussian readings (Lancaster 1958; Mehler's formula), the cross-view functions are products
    of Hermite polynomials of the readings. A function ranks at ∏ᵢ ρᵢ^kᵢ:
    - a factor at ρᵢ;
    - its square at ρᵢ²;
    - a product of two factors at ρᵢρⱼ.

    A code on the sphere needs n + 1 units for n factors. The predicted width is therefore the larger of n + 1 and
    the weakest factor's rank among all functions.
  - **The model.**
    - Content c ~ N(0, I₄). Each view reads factor i with its own Gaussian noise, so the two readings correlate ρᵢ.
    - Each view is mixed by its own fixed random invertible map. Two MLP encoders, one per view, are trained with
      the recipe's InfoNCE: batch-standardized, put on the sphere, τ = .1, cross-view negatives only.
    - Fresh samples every step, batch 256, 8,000 steps.
  - **Regimes** (ρ of factors 1–4) and the widths predicted:
    - A (.9, .9, .9, .85): 5. No curve ranks above factor 4, so the matched width is enough.
    - B (.9, .9, .9, .78): 10. Six degree-2 curves of the strong factors (.81) rank above factor 4.
    - C (.87, .87, .87, .78): 5. This is B with the strong factors made noisier: their curves fall to .757, below
      factor 4.
    - D (.95, .8, .8, .8): 7. Factor 1's curves of degree 2, 3 and 4 (.90, .86, .81) rank above the three weak
      factors.
  - **Runs.** Widths 5, 6, 7, 8, 10 and 12 (5 is the matched width), seeds 0–2.
  - **Readout.** A factor is held when kernel ridge reads it from the code with R² ≥ .5 in both views. A code is
    complete when it holds all four.
  - **Rules:**
    - **Control.** A must be complete in at least 2 of 3 seeds at every width. If it is not, the training is
      inadequate and S1a–c are void.
    - **S1a, the rescue.** At width 5, B complete in at most 1 of 3 and C in at least 2 of 3: works. C no better than
      B: fails. Otherwise unresolved.
    - **S1b, the width.** B complete in at most 1 of 3 at each of widths 5–7, and in at least 2 of 3 at 10 and 12:
      works. B complete in 2 of 3 at width 7 or narrower: fails, because the count overstates the curves InfoNCE
      keeps. Otherwise unresolved.
    - **S1c, which factor.** In B's incomplete codes, factor 4 is the one lost in at least 80%: works.
  - **Described only:** D; the curves' linear R² in the wide codes (do the extra units carry them?); the loss.
  - **Expectation: S1a and S1c work. S1b is partial: B completes before 10, at 7–10.** InfoNCE at τ = .1 may keep
    fewer curves than the count. Confidence is moderate.
  - **Read 1 Dec about 12:20** (`spectral/s1_report.txt`; all 72 runs). **Every code is complete, in every regime
    and at every width** (3 of 3 throughout). Each factor's reading has R² .96–1.00, factor 4 included.
    - Control: met. **S1a fails** (at width 5, B is 3/3, so C cannot do better). **S1b fails** (B is complete from
      width 5, not 10). **S1c is not testable** (B is never incomplete). D is complete from width 5, not 7.
    - Wide codes do carry curves: at width 12, the strong factors' squares and products read linearly at R² .66–.83.
      But the matched-width code never gives up a factor for them.
    - **Expectation: wrong.** The population form of the account is refuted. With fresh samples and batches of 256,
      InfoNCE on the sphere keeps every factor at the matched width, however the curves rank. That is what the
      multiview theorem says. The ranking describes spectral (CCA-type) losses, not InfoNCE's sphere entropy.
      S2 asks whether finite data changes this.
- **Spectral check S2, the bank's finite data** (predictions written 1 Dec about 11:40, before any S2 run and after
  S1's A and B were read; the user asked for it).
  - **Why.** In S1, B was complete at every width, including 5. That refutes the population form of the account.
    InfoNCE's sphere entropy keeps a code that fills the sphere, however the curves rank. The draft's own account
    says matched width fails only with finite data, where entropy is seen at the batch's resolution. S2 asks whether
    such failures appear at the bank's scale, and whether the ranking decides them.
  - **Changes from S1 (nothing else changes):**
    - one fixed training set of 2,000 subjects per regime, the same for every seed and width;
    - batch 32, 20,000 steps (320 epochs, as the bank's runs);
    - widths 5, 6, 8 and 10;
    - seeds 0–5.

    Readouts are on fresh test subjects, as in S1.
  - **The accounts' predictions:**
    - Finite-data entropy (the draft): matched-width failures appear and lose the weakest factor. Wider codes fail
      less.
    - Finite-sample ranking: failures appear mainly where curves outrank the weakest factor, B more than A and C.
    - Neither: no failures. The bank's failure then needs something the simulation lacks, such as images,
      view-specific style or the CNN.
  - **Rules:**
    - **S2-0, do failures appear?** At width 5, A, B and C have 18 codes together. 3 or more incomplete: works.
      None: fails. 1 or 2: unresolved.
    - **S2a, does the ranking decide?** At width 5, B has at least 3 more incomplete codes (of 6) than A, and than
      C: works. B within 1 of the larger of A and C: fails. Otherwise unresolved. Read only if S2-0 works.
    - **S2b, does width fix it?** Pooled over the four regimes, width 10's incomplete codes are at most half of
      width 5's: works. Read only if width 5 has at least 3 incomplete codes.
    - **S2c, which factor?** In incomplete codes, the weakest factor is lost (factor 4 in A–C; one of 2–4 in D) in at
      least 80%: works.
  - **Described only:** D; each code's weakest factor R²; the curves' linear R²; the training loss against the test
    loss.
  - **Expectation: S2-0 works (a few failures at width 5, mostly in B and C), S2b and S2c work, and S2a is
    unresolved.** Confidence is low. The draft's account predicts B fails more than C, because curves of
    better-read factors cost less agreement. So S2a cannot cleanly separate the two accounts.
  - **Stopped 1 Dec 12:41 at the user's request**, after 30 of 96 runs; C and D never ran
    (`spectral/s2_report_partial.txt`).
    - **Every code that ran is complete:** A at widths 5, 6, 8 and 10 (24 of 24), and B at width 5 (6 of 6). Each
      factor's reading has R² .96–.98.
    - The encoders overfit the 2,000 subjects (InfoNCE 1.68 on training batches, 2.73 on fresh ones), yet still keep
      every factor.
    - S2-0 is not read formally, since C is missing. None of the 12 width-5 codes that ran is incomplete.
    - **Reading:** finite data and batches of 32 do not, on their own, make InfoNCE drop a noisily shared factor at the
      matched width. Within the rules' own terms ("neither"), the bank's failure needs something the simulation
      lacks. S4 tests the leading candidate.
- **Completeness is testable: check S3** (predictions written 1 Dec about 12:00, before any S3 run; the user asked
  for it). The working note is `paper/completeness-test.md`.
  - **The claim.** Under the multiview model (injective views, styles independent given the content), a code that
    carries content only is complete exactly when the two views are independent given the code.
  - **The test.** The Generalised Covariance Measure (GCM; Shah & Peters 2020):
    - regress features of each view on the code (kernel ridge, one half of the subjects);
    - on the other half, take the largest normalized covariance between the two views' residuals;
    - calibrate it by a Gaussian multiplier bootstrap.

    It is valid when the regressions converge, and no conditional-independence test is valid without some such
    assumption.
  - **The simulation.** No training: the codes are built directly, so completeness is known.
    - The views are as in S1: factors 1–3 at ρ = .9, factor 4 at ρ_w.
    - A complete code is a fixed random invertible map of all four readings.
    - An incomplete code maps readings 1–3 plus the curve y₁² − 1, so factor 4 is traded for a curve, as the bank's
      failures do.
    - Features: each view's own input (p = 4), or that input plus 60 independent noise features (p = 64, as a
      backbone carrying style).
    - ρ_w ∈ {.2, .35, .5, .78}; N ∈ {500, 1000, 2000} subjects; 10 replicates per cell; α = .05.
  - **Rules:**
    - **S3-size.** Complete codes are rejected in at most 10% of replicates in every cell with N ≥ 1000: the test is
      valid. N = 500 is described.
    - **S3-power.** Incomplete codes at ρ_w = .78, the simulation's weak factor, are rejected in at least 90% of
      replicates at N ≥ 1000 with either feature set.
    - **S3-scaling.** The smallest ρ_w rejected in at least 80% of replicates is lower at N = 2000 than at N = 500,
      and higher with p = 64 than with p = 4. Each part works or fails on its own.
      - A cell where no ρ_w reaches 80% counts as above every level.
      - N part, per feature set: works if lower at 2000 than at 500 for both feature sets; fails if lower for
        neither. A feature set already at the lowest level (.2) at N = 500 is not testable.
      - p part, per N: works if higher with p = 64 at 2 or 3 of the three N; fails at none; otherwise unresolved.
  - **Expectation:** all three hold. ρ_w = .2 is detected only at N = 2000 with p = 4. The power formula behind it:
    residual covariance ≈ ρ_w times the features' loading on factor 4, against a threshold of about √(2 log p²) / √(N/2).
  - **Read 1 Dec about 12:50** (`spectral/s3_report.txt`; all 48 cells). **S3-size fails: the test is not valid as
    specified.**
    - Complete codes are rejected in 20–50% of replicates with p = 4, and in 40–100% with p = 64, against at most
      10% allowed.
    - **S3-power works:** ρ_w = .78 is rejected in 100%. But with the size this far off, that means little.
    - **S3-scaling:** the N part works (the smallest detected ρ_w falls from .35 at N = 500 to .2 at 2000, for both
      feature sets). The p part is unresolved (higher with p = 64 only at N = 1000).
    - **Post hoc, not a rule** (`spectral/s3_ranking_posthoc.txt`): the statistic still ranks codes.
      - With p = 4, complete codes stay flat at T ≈ 2.7 for every N, while incomplete ones climb with N (ρ_w = .78:
        8.2, 12.2, 16.1). AUC is .96–1.00 at ρ_w ≥ .35, and .99–1.00 at ρ_w = .2 from N = 1000.
      - With p = 64, complete codes' T grows with N (4.4 to 7.8), and ranking fails at ρ_w = .2 (AUC .23–.48).
    - **Reading.** The equivalence stands. As run, the absolute test is miscalibrated: regression error that both
      views share leaves their residuals correlated, the failure mode Shah & Peters warn of. With 60 noise
      features, a single joint CV choice underfit the real ones. A comparison between codes (a ranking) works with
      few, content-bearing features, which is how ρ1 and the cross-seed score are used. The claim, as it stands, is
      "completeness can be compared without labels given good features", not "certified with valid p-values".
      Untested fix: CV per feature, a finer grid, and cross-fitting both halves.
- **Faint factor: check S4** (predictions written 1 Dec about 12:45, before any S4 run; the user asked for it).
  - **Why.** S1 and S2 never lost a factor. In them, every factor has the same signal strength in the input; factor 4
    is only read with more noise. In the bank, the lost direction is faint: the ventricle–burden residual left after
    its causes, with burden barely visible in T1. Faint features are learned last, as in the bank (seed 4's slow
    creep). So the candidate mechanism is a training-dynamics one: the matched-width code fills its last slot before
    the faint factor arrives.
  - **Design.** S2's setting (2,000 fixed subjects, batch 32, 20,000 steps) with regime A's ρ (.9, .9, .9, .85),
    which S1 and S2 always completed.
    - Factor 4's reading is multiplied by a ∈ {1, .3, .1} before each view's mixing. Its cross-view correlation is
      unchanged, and it can still be recovered exactly.
    - Optionally each view gets 4 style inputs (independent standard normals, not shared) mixed in with the
      readings: 8 inputs per view.
    - Widths 5 (matched) and 8; seeds 0–5; 72 runs. The readout is as in S1 and S2.
  - **Rules:**
    - **S4-0, the control.** At a = 1 without style, complete in at least 5 of 6 seeds at width 5. If not, S4a–c
      are void.
    - **S4a, does faintness cause failures?** At a = .1 and width 5, at least 2 of 6 seeds incomplete in at least one
      style condition: works. All 12 complete: fails. Otherwise unresolved.
    - **S4b, does width fix it?** At a = .1, pooled over style, width 8 has at most half of width 5's incomplete codes:
      works. Read only if width 5 has at least 2.
    - **S4c, which factor?** Factor 4 is lost in at least 80% of incomplete codes: works.
  - **Described only:** a = .3; style against no style; each factor's R² by condition.
  - **Expectation:** S4a works with style at a = .1, perhaps not without; S4b and S4c work. Confidence is low.
  - **What follows.** If S4a works, the simulation reproduces the bank's failure, and the mechanism (faint factors
    learned last, a full code by then) goes in the theory section. If it fails, the matched-width failure is
    presented as an empirical finding on realistic images, with the population theorem confirmed in simulation.
  - **Read 1 Dec about 13:30** (`spectral/s4_report.txt`; all 72 runs, the control reusing S2's identical runs).
    - Control: met (6 of 6).
    - **S4a works.** Faint with style: 6 of 6 incomplete at width 5, factor 4's R² about 0. Faint without style: 0 of
      6 incomplete (R² .96).
    - **S4b fails.** Width 8 is also 6 of 6 incomplete (R² .06).
    - **S4c works.** Factor 4 is the one lost in 12 of 12.
    - Described: style alone lowers every factor's R² to about .7–.8, but all hold. At a = .3 with style, all hold.
    - **Expectation:** S4a and S4c right; S4b wrong.
    - **Reading.** This is the first simulated loss. A factor that is faint *and* mixed with unshared style is never
      learned, at either width, with ordinary batches. Width does not rescue it, so the cause is not too few units
      but too little pay. That fits saturation (InfoNCE stops paying once the batch is told apart) and stage 62,
      where plain InfoNCE lost own parts even at 10 units. On the bank the rescue is code batches. S5 tests them on
      the bank's structure. A code-batch arm on S4's failing case would be the direct check, and was not run.
- **The bank's own structure: check S5** (predictions written 1 Dec about 13:10, before any S5 run; the user asked
  for it).
  - **Why.** S1 and S2 never failed, yet on the bank plain InfoNCE loses own parts even at 10 units. Stage 62 found 4
    own directions with uniform batches and no prediction term, 5 with the prediction term, and 7 with code batches
    too. The candidate is saturation: InfoNCE stops paying once the batch is told apart. Strong factors separate a
    batch of 32, so the small, weakly shared own parts earn nothing, and code batches restore the pay. S1 and S2 had
    4 independent, equally shared factors, so they could not show this. S5 copies the bank's causal model and its
    measure.
  - **Content.** The bank's SCM (`bank.causal_scm(42)`):
    - edges brain → ventricle → burden → temporal ← thickness ← brain, and temporal → sulcal; lr on its own;
    - each child is leaky_relu(weighted parents, .2) plus .4 times its own noise; roots have unit noise;
    - the own parts are those noises.
  - **Views.** Each view reads all 7 factors with its own Gaussian noise of .15 (in factor units). The exception is
    burden in T1, read at .6, because the lesion is faint there. Each view adds 3 style inputs (independent, not
    shared), and the 10 inputs are mixed by that view's own fixed random invertible map.
  - **Training.** Two MLP encoders (256, 256); 2,000 fixed subjects; batch 32; 20,000 steps; the recipe's InfoNCE
    (τ = .1, batch-standardized, sphere, cross-view negatives).
    - **Ordinary batches:** shuffled epochs.
    - **Code batches:** every 500 steps, both views' codes for all training subjects are standardized and joined.
      Each batch is an anchor and its 31 nearest neighbours there.
  - **Runs.** Widths 8 (the matched width, 7 + 1) and 10; seeds 0–5; both batchings; 24 runs.
  - **The bank's hold rule.** For each view, cross-validated ridge from the code to the 7 standardized own parts, on
    3,000 fresh test subjects. R² is taken along every direction of the own parts' space, and the last (smallest)
    value is read. A code holds when the last value is at least .40 in both views.
  - **Rules:**
    - **S5-0, does the simulation reproduce the bank's default?** Ordinary batches at width 10 fail in at least 4 of
      6 seeds: works. In 1 or none: fails. Otherwise unresolved.
    - **S5a, do code batches restore the own parts?** Code batches at width 10 hold in at least 5 of 6, and in at
      least 3 more seeds than ordinary batches at width 10: works. No more than ordinary batches: fails. Otherwise
      unresolved.
    - **S5c, which parts are lost?** In failing codes, the own part with the lowest R² belongs to a child (ventricle,
      burden, thickness, temporal, sulcal), not to brain or lr, in at least 80%: works.
  - **Described only:** width 8 under both batchings (does it split as the bank's 8-unit codes do?); each own part's
    R² per view; each own part's cross-view sharing, measured from the readings.
  - **Expectation: S5-0, S5a and S5c work.** This is the mechanism the bank's own record suggests. Confidence is
    moderate. The risk: a small MLP on 10 inputs may learn everything anyway, as in S1 and S2.
  - **Read 1 Dec about 13:40** (`spectral/s5_report.txt`; all 24 runs). **Every code fails, in both batchings and at
    both widths.** By the letter: S5-0 works, S5a fails, S5c works. **But the design was wrong, so the rules do not
    measure what they were meant to.**
    - The described sharing table shows the problem. T1's readings determine burden's own part with R² .31 at most:
      T1's reading noise for burden (.6) was set too high. That is below the rule's .40, so no code could hold in
      T1, and every verdict reflects that ceiling.
    - The bank's complete codes do reach .40 in T1 (last values about .5–.6), so the bank reads burden's own part in
      T1 better than this simulation did. This was a design error, made before the run, and found only in the
      results.
    - **Still informative (described):** code batches change the code in stage 62's direction.
      - With ordinary batches, even the strong roots are read poorly by the linear readout: brain .23–.29, lr .40–.58.
      - With code batches they reach .92. The children's own parts rise slightly, from about .55 to .59. Burden
        stays near .1.
    - **Next, if wanted:** rerun with burden's T1 noise set so that T1's ceiling is above .40, with rules rewritten
      before the rerun.
- **Checks S4-cb and S5b** (rules written 1 Dec about 13:50, before either ran; the user asked for both).
  - **A design check first** (on readings, not codes; it decides nothing about codes). It computes the hold rule's
    ceiling when the "code" is a view's own readings.
    - At T1 burden noise .6 (S5): .29–.30 in T1, which is why S5 could not hold.
    - At .3: .46 for the readings alone and .61 with their leaky-ReLU features in T1; .46 and .74 in FLAIR. Burden's
      own part is .57–.62 in T1 against .75–.83 in FLAIR.
    - Even with no faintness, a code linear in the readings tops out about .46, because own parts are non-linear in
      the factors. The rule is reachable but tight.
  - **S4-cb, do code batches rescue a faint factor buried in style?** S4's failing case exactly (regime A, a = .1, 4
    style inputs, 2,000 subjects, batch 32, 20,000 steps, widths 5 and 8, seeds 0–5), but with code batches. The
    neighbourhoods are rebuilt every 500 steps on both views' standardized codes, joined: an anchor and its 31
    nearest.
    - **Rule:** complete (kernel R² ≥ .5 for every factor in both views, as S4) in at least 4 of 6 seeds at width 5
      or at width 8: works. At most 1 of 6 at both widths: fails. Otherwise unresolved. Ordinary batches were 0 of 6
      at both widths.
    - **Expectation: works.** Neighbour batches cannot be told apart by the strong factors alone, so the faint one
      pays. Confidence is moderate.
  - **S5b, S5 with burden's T1 noise at .3.** Everything else is as S5, and so are its rules (S5-0, S5a, S5c) and
    its readout.
    - **Expectation:** S5-0 works (ordinary batches fail at 10) and S5c works. S5a is unresolved or works: code
      batches hold in some seeds. Confidence is low, because the rule sits close to the ceiling.
  - **Read 1 Dec about 14:20** (`spectral/s4cb_report.txt`, `spectral/s5b_report.txt`).
    - **S4-cb fails.** With code batches the case is 0 of 6 complete at both widths, and worse than with ordinary
      batches: factors 1–3 fall to R² .09–.10 (.7–.8 with ordinary batches), and factor 4 stays at 0.
    - **S5b: S5-0 works** (ordinary batches fail 6 of 6 at width 10, last direction .05–.13). **S5a fails** (code
      batches hold in 0 of 6 at either width). **S5c fails by a hair** (a child's own part is the weakest in 19 of
      24, 79% against 80%; the other 5 are brain or lr in ordinary-batch codes).
    - Described: code batches lift the last direction from .06–.08 to .29–.31 and the roots' own parts from
      .23–.63 to .91–.93, but no code reaches .40 in both views.
    - **Expectation:** S5-0 right; S4-cb, S5a and S5c wrong.
    - **Reading.**
      - The simulation now reproduces the bank's *default*. Plain InfoNCE with ordinary batches fails the bank's
        hold rule at either width, with the own parts poorly readable linearly, as stage 62 found at 10 units.
      - It does not reproduce the *rescue*. Code batches alone help the strong factors but complete no code. With
        a faint factor buried in style they flatten every factor: batches of near neighbours train only fine
        distinctions and lose the code's overall layout.
      - On the bank, code batches were never used alone. Stage 62 added them on top of the prediction term, which
        these simulations lack. So the rescue likely needs both: code batches make the weak parts pay, and
        prediction keeps the layout. Untested here.
- **Coupling: check S6** (rules written 1 Dec about 15:00, before any S6 run; the user's hypothesis).
  - **The hypothesis.** The main source is the causal coupling, not faintness. A child is recovered through its
    parents, and its own part (the residual after them) is dropped.
    - The mechanism: InfoNCE registers at most log B of shared information, about 3.5 nats at B = 32. Strongly
      shared parents fill that, so information beyond them earns nothing.
    - In the bank's own logs the loss falls from about 7 to about 0.28 in both a failing seed (s7) and a holding
      one (s10). Both tell their batches apart.
  - **Design.** `bank_like_sim.py` as S5, with two changes: no faintness (burden read in T1 at .15, like every
    factor), and 3 style inputs per view, as before.
    - The children's own-part scale s ∈ {.2, .4 (the bank), .8}. At .8 a child's own part is most of its
      variation; at .2 it is a sliver.
    - Ordinary batches of 32, widths 8 and 10, seeds 0–5.
    - A mechanism arm: s = .4, width 10, batch 256 (budget log 256 ≈ 5.5 nats), seeds 0–5.
  - **Readout.** Own parts are non-linear in the factors, so codes are judged against what the views' own readings
    allow.
    - For each view: kernel ridge R² (RBF, CV) of each own part from the code, and from that view's readings
      (the ceiling), on the same test subjects.
    - An own part is kept when the code's R² is at least .7 of the ceiling in both views. A code is complete when
      it keeps all 7.
    - The bank's linear hold rule is reported beside it, described only.
  - **Rules:**
    - **S6a, does coupling cause the loss?** At width 10, s = .8 complete in at least 4 of 6, and s = .2 in at most 2
      of 6: works. s = .2 within 1 of s = .8: fails. Otherwise unresolved.
    - **S6b, is it the batch budget?** At s = .4 and width 10, batch 256 complete in at least 3 more seeds than batch
      32: works. No more: fails. Otherwise unresolved.
    - **S6c, which parts?** In incomplete codes, every part lost is a child's own part, in at least 80% of codes:
      works.
  - **Described only:** width 8; the linear hold rule; each own part's ratio to its ceiling.
  - **Expectation: S6a and S6c work; S6b works.** Confidence is moderate for S6a and S6c, low for S6b: a larger
    batch also changes the optimization.
  - **Read 1 Dec about 15:40** (`spectral/s6_report.txt`; all 42 runs).
    - **S6a works.** Coupling alone, with no faintness, decides the loss. At width 10: s = .8 complete 6 of 6,
      s = .4 (the bank) 1 of 6, s = .2 0 of 6. At width 8: 6, 2 and 0 of 6.
      - The children's own parts suffer most. At s = .2 they keep .32–.47 of their ceiling, against .71–.72 for
        brain and lr.
    - **S6b fails.** Batch 256 at s = .4 is 0 of 6 (batch 32: 1 of 6), and every part keeps less (.35–.49 of
      ceiling).
      - Confound: at a fixed 20,000 steps, batch 256 means 2,560 epochs over the 2,000 subjects against 320. The
        final training loss is higher (.76 against .21).
      - So a bigger batch is not a clean test of the log B budget here. The budget account is unsupported, not
        refuted.
    - **S6c fails.** Only children's own parts are lost in 13 of 27 incomplete codes. The other 14 also lose a root:
      all 6 batch-256 codes, and tight-coupling codes where brain or lr sit just under .7 of ceiling.
    - Described: the bank's linear hold rule passes 6 of 6 at s = .8 and width 8, but 0 of 6 at width 10, though all
      six are complete non-linearly. The wider codes hold the content in a less linear form.
    - **Expectation:** S6a right; S6b and S6c wrong.
    - **Reading.** The user's hypothesis is supported. The tighter children follow their parents, the more of their
      own parts plain InfoNCE loses, with no faintness needed. At the bank's coupling it loses them in most seeds.
      Why is still open. A larger batch did not help, but that test was confounded by epochs.
- **Mixed batches: check S7** (rules written 1 Dec about 15:20, before any S7 run and before S6's results; the user
  asked for it).
  - **The idea.** Every batch is half the anchor and its 15 nearest neighbours on the current code (rebuilt every
    500 steps on both views' standardized codes, joined) and half 16 random other subjects.
    - The neighbour half is matched on what the code holds, so only the residuals tell those subjects apart: the
      conditional term.
    - The random half keeps the ordinary term, which should keep the code's overall layout. Code batches alone
      lost it in S4-cb.
    - It is one loss, with no prediction term.
  - **S7a, the bank-like setting at the bank's coupling.** S6's setting: s = .4, burden read at .15 in T1 as
    elsewhere, 3 style inputs, batch 32. Code batches and mixed batches at widths 8 and 10, seeds 0–5. Ordinary
    batches are S6's runs of the same setting. Readout as S6: complete = all 7 own parts at least .7 of the readings'
    ceiling in both views.
    - **Rule:** at width 10, mixed batches complete in at least 4 of 6, and in at least 3 more seeds than the better
      of ordinary and code batches: works. No more than the better of the two: fails. Otherwise unresolved.
    - Read only if ordinary batches there complete in at most 2 of 6, so that there is a failure to rescue.
      Otherwise not testable.
  - **S7b, S4's failing case** (regime A, a = .1, 4 style inputs, 2,000 subjects, batch 32), with mixed batches,
    widths 5 and 8, seeds 0–5. Ordinary and code batches were 0 of 6 at both widths.
    - **Rule:** complete (kernel R² ≥ .5 for every factor in both views) in at least 4 of 6 at width 5 or 8: works.
      At most 1 of 6 at both widths: fails. Otherwise unresolved.
  - **Described only:** the bank's linear hold rule; width 8 in S7a; each part's ratio to its ceiling; factors 1–3
    in S7b.
  - **Expectation:** S7a works, with low confidence. S7b is unresolved or fails: a factor buried in style may need
    more than conditioning.
  - **Read 1 Dec about 16:15** (`spectral/s7_report.txt`; all runs).
    - **S7a fails:** mixed batches complete 1 of 6 at width 10, no better than ordinary batches (1 of 6).
    - **But code batches rescue in this setting:** 5 of 6 complete at width 10 and 6 of 6 at width 8, against
      ordinary batches' 1 and 2. They lift the roots to .95–.96 of ceiling and every child above .73.
    - The bank's linear hold rule stays low even then (code batches hold 1–2 of 6). That rule's ceiling here is
      about .46 (see S4-cb's design check).
    - **S7b fails:** in S4's faint-plus-style case, mixed batches keep factors 1–3 (R² .82–.87, where code batches
      flattened them) but still lose factor 4 (0 of 6 at both widths).
    - **Expectation:** S7a wrong; S7b right.
    - **Reading.**
      - With coupling and no faintness, conditioning on the whole current code is what works. Half random
        negatives undo it: the easy half lets the strong factors separate the batch again.
      - This reproduces the bank's rescue by code batches (stage 62) without a prediction term. S5b's failure of
        code batches came from burden's faintness in T1, and from the linear rule's ceiling.
      - A factor that is both faint and buried in style is still lost under every batching tried: ordinary, code
        or mixed.
- **Fixes borrowed from causal inference: check S8** (rules written 1 Dec about 16:15, before any S8 run and before
  S7's final report; the user asked for it).
  - **Setting:** S6's bank-like simulation with no faintness (burden read at .15 in T1), 3 style inputs, batch 32,
    20,000 steps, at the bank's coupling (s = .4) and at tight coupling (s = .2). Seeds 0–5. Readout as S6:
    complete = all 7 own parts at least .7 of the readings' ceiling in both views.
  - **Arm "partial", conditioning on the parents rather than everything (the backdoor idea).** Mixed batches as in
    S7, except that the neighbours are found on the joined code's top 2 principal directions, the dominant
    root-like content, not on the whole code. Width 10.
  - **Arm "residual", partialling out the code (Frisch–Waugh–Lovell, double machine learning).**
    - Every 500 steps, each view's input is regressed on that view's current standardized code. The regression is
      ridge on 256 random Fourier features, cross-fitted in 2 folds over the training subjects.
    - A second encoder per view (MLP 128, 128) maps the residual inputs to 3 extra units, trained by the recipe's
      InfoNCE across views.
    - The main code is trained by the ordinary InfoNCE at width 10, with ordinary batches. The code read out is the
      main 10 units plus the 3 residual units.
  - **New baselines:** ordinary batches at width 13 (the residual arm's unit count), at both couplings. At s = .2,
    code batches and S7's mixed batches at width 10. At s = .4, S6's and S7's runs are reused.
  - **Rules:**
    - **S8a, conditioning on the dominant content.** Partial complete in at least 2 more seeds than mixed batches at
      one coupling, and in no fewer at the other: works. No more at either: fails. Otherwise unresolved.
    - **S8b, the residual term.** Residual complete in at least 3 more seeds than ordinary batches at width 13 at one
      coupling, and in no fewer at the other: works. No more at either: fails. Otherwise unresolved.
  - **Described only:** each arm against code batches; each own part's ratio to its ceiling; the bank's linear hold
    rule; the residual units' own-part content.
  - **Expectation:** S8a unresolved or works. S8b works at s = .4, perhaps not at .2. Confidence is low: both are
    new, untuned, and run in one pass.
  - **Read 1 Dec about 17:10** (`spectral/s8_report.txt`; all runs). Complete codes of 6, width 10 unless stated:

    | coupling | ordinary | ordinary, 13 units | code | mixed | partial | residual (10 + 3) |
    |---|---|---|---|---|---|---|
    | .4 (the bank) | 1 | 0 | 5 | 1 | 3 | 1 |
    | .2 (tight) | 0 | 0 | 0 | 0 | 0 | 0 |

    - **S8a works by the letter:** partial completes 2 more than mixed at .4 and the same at .2. But it stays below
      code batches (3 against 5).
    - **S8b is unresolved:** residual completes 1 more than ordinary batches at 13 units at .4, and none at .2.
    - **At tight coupling nothing completes, code batches included.** Under code batches the roots reach .95–.96 of
      their ceiling but the children only .39–.52.
    - **Expectation:** S8a right; S8b wrong (no clear gain at .4).
    - **Reading.**
      - Conditioning on the dominant content helps, but conditioning on the whole code helps more. The residual term
        adds little.
      - Every method tried fails once children follow their causes tightly. Code batches rescue the bank's
        coupling, not tighter coupling.
- **Partial conditioning on the faint factor buried in style: check S9** (rules written 1 Dec about 16:50, before
  its runs and before S8's full report; the user asked for it).
  - **Why.** Code batches complete the bank-like codes but flattened every factor in S4's faint-plus-style case
    (S4-cb). Mixed batches kept the layout but lost the faint factor (S7b). Partial (S8's arm) conditions only on the
    dominant directions and keeps random subjects in every batch. Does it keep the layout *and* recover the factor
    there? If so, it is the more general choice; if not, code batches with the prediction term stay the
    recommendation.
  - **Design.** S4's failing case exactly: regime A, factor 4 at a = .1, 4 style inputs, 2,000 subjects, batch 32,
    20,000 steps, widths 5 and 8, seeds 0–5.
    - The partial arm as in S8: every 500 steps the joined standardized code's top 2 principal directions.
    - Each batch is an anchor and its 15 nearest neighbours on those, plus 16 random other subjects.
  - **Rule:** complete (kernel R² ≥ .5 for every factor in both views) in at least 4 of 6 at width 5 or 8: works.
    At most 1 of 6 at both widths: fails. Otherwise unresolved. The other batchings scored 0 of 6 at both widths.
  - **Described only:** factors 1–3's lowest R² (is the layout kept?) and factor 4's R².
  - **Expectation: fails.** The layout is kept, as with mixed batches, but factor 4 is still lost. Confidence is
    moderate.
  - **Read 1 Dec about 17:15** (`spectral/s9_report.txt`). **S9 fails:** 0 of 6 complete at both widths.
    - The layout is kept: factors 1–3 at .77–.85.
    - Factor 4 is lost in every seed (R² −.03 to .08).
    - **Expectation:** right.
    - **Reading.** No batching tried recovers a factor that is both faint and buried in unshared style: ordinary,
      code, mixed or partial, at widths 5 and 8. Code batches are not more general than partial conditioning, and
      partial conditioning is not more general either. That case needs something else.
- **Check S10: views that overlap in part, then an additive-noise step** (rules written 1 Dec about 19:25, before its
  code ran; the user asked for it). Code: `spectral/partial_views.py`. Outputs: `spectral/s10/` and
  `s10_report.txt`.
  - **Why.** Independence does not identify the own parts (stage 104), so a route with a guarantee is needed, and
    each adds an ingredient. For views the ingredient is partial overlap (Yao et al. 2024).
    - A pair of views identifies exactly the factors both see. A pair that shares one factor identifies that factor
      on its own.
    - Then residualize each identified factor on the earlier ones in causal order. In an additive-noise model, the
      residual on all earlier factors is the own part (Hoyer et al. 2009; Peters et al. 2014).
  - **Set-up:** S6's setting at couplings .4 (the bank's) and .2 (tight), with 6 seeds each.
    - That setting is: the bank's SCM; reading noise .15 for every factor, nothing faint; 3 style inputs per view;
      2,000 training and 3,000 test subjects; ordinary batches of 32; 20,000 steps; Adam 1e-3.
    - **The views:** fourteen region views, two per factor f.
      - View a reads f and its parents; for a root, one child.
      - View b reads f and its children; for a leaf, another factor.
      - So each pair shares exactly f, and each view's other factor is causally linked to f, the hard case.
      - Each view reads its factors with noise .15, adds 3 style inputs of its own, and mixes them by its own fixed
        random invertible map.
    - **The encoders:** one 1-unit encoder per view (MLP 256, 256). Each pair trains by InfoNCE with a Euclidean
      similarity: each unit standardized over the batch; logits −(a − b)²/τ with τ = .2; both directions. All seven
      pairs train at once.
    - **The two sets:** set A is the seven a-view units, set B the seven b-view units.
    - **The additive-noise step,** fitted on training subjects: in a causal order, each unit's residual on all
      earlier units (kernel ridge; penalty and width by 3-fold CV). Two orders: the true one, and the one RESIT
      finds on the training units (Peters et al. 2014).
  - **Readouts,** on the 3,000 test subjects, per set, as S6–S8:
    - complete: each own part's kernel R² is at least .7 of the readings' ceiling;
    - the hold rule, linear;
    - a code is complete, or holds, when both sets are.
    - **Identified:** a factor counts as identified in a set when both hold:
      - its unit reads the factor at ≥ .9 of what that view's own reading of the factor gives (kernel R²);
      - the factor explains ≥ .9 of the unit, so little else leaks in.
  - **Rules:**
    - **S10a, identification at .4.** All seven factors identified in both sets in at least 5 of 6 seeds: works. 3
      or fewer: fails. 4: unresolved.
    - **S10b, complete after the step (.4, true order).** At least 5 of 6: works. 3 or fewer: fails. For
      reference, from S8: code batches 5 of 6, ordinary batches 1 of 6.
    - **S10c, holds linearly after the step (.4, true order).** At least 5 of 6: works. 3 or fewer: fails. For
      reference: ordinary batches 0 of 6, code batches 1 of 6.
    - **S10d, tight coupling (.2, true order, complete).** At least 4 of 6: works. 1 or fewer: fails. Otherwise
      unresolved. For reference, every batching tried: 0 of 6.
  - **Described only:**
    - the RESIT order (edges reversed) and its results;
    - the units before the step;
    - the step applied to the true readings, its ceiling;
    - per-factor identification numbers;
    - the hold rule at .2.
  - **Expectation:** S10a, S10b and S10c work, with moderate confidence. S10d is unresolved, with low confidence: at
    .2 the own part (variance .04) is close to the reading noise (.0225), which caps any method.
  - **Caveat for the reading:** the design gives every factor a pair that shares it alone, the theory's best case. It
    does not test whether brain regions offer such pairs, when a global factor like brain size appears in most of
    them.
  - **Read 1 Dec about 22:20** (`spectral/s10_report.txt`; the grid ran 20:08–22:18, not the 15–20 minutes I
    estimated). **S10a fails (0 of 6). S10b works (6 of 6). S10c works (6 of 6). S10d fails (0 of 6).**

    | | coupling .4 | coupling .2 |
    |---|---|---|
    | all seven identified in both sets | 0 of 6 | 0 of 6 |
    | identified per factor (of 12 set-seeds) | temporal 4, sulcal 0, the other five 12 | temporal 0, sulcal 0, the other five 12 |
    | the factor's share of its unit | temporal, sulcal .87; the others .94–.97 | temporal .71, sulcal .65; the others .93–.97 |
    | units before the step: complete, holds, last | 6, 6, .42–.46 | 0, 0, .08–.11 |
    | after the step, true order | 6, 6, .53–.56 | 0, 0, .12–.14 |
    | after the step, RESIT's order | 6, 6, .50–.54 | 0, 0, .11–.13 |
    | the step on the readings (its ceiling) | 6, 6, .70 | 6, 0, .37 |
    | RESIT's order, edges reversed (of 6) | 0–3; none in half the set-seeds | 2–3 in every set-seed |

    - **Expectation:** S10a wrong (expected to work); S10b and S10c right; S10d fails where I expected unresolved.
    - **Reading.**
      - **At the bank's coupling, both counts pass:** 6 of 6 complete and 6 of 6 hold, against code batches' 5 and 1
        and ordinary batches' 1 and 0 in the same setting (S8).
      - **The views do the work, not the step.** The units already complete and hold before it. The step leaves each
        own part's kernel ratio where it was (.85–.99) and lifts the linear worst direction from .42–.46 to .53–.56.
        That is what an invertible triangular step should do: it adds nothing a kernel readout could not already
        reach, it only makes it linear.
      - **RESIT's order is good enough at .4:** 6 of 6 on both counts, even with up to 3 edges reversed.
      - **Identification is close, not clean.** Five of seven factors are identified in every set-seed. Temporal's
        and sulcal's units carry .13 of something else at .4 and .29–.35 at .2. Likely cause: the views read their
        factors with noise, so the best estimate of the shared factor also uses the relatives in the same view
        (temporal's two parents; sulcal's parent, and brain). The pair's alignment then rewards leaking them, more so
        the better the relatives predict the factor, which is tight coupling. The partial-overlap guarantee assumes
        views that can align exactly, which noisy readings do not allow.
      - **Tight coupling still defeats it, for two reasons.** The units leak more (above). And the own parts are
        small: the step on the readings themselves is complete in 6 of 6 but holds in none (last .37), so at .2 the
        linear rule is out of reach even with perfect identification, as the expectation said. The units are not
        complete either (burden .67 and sulcal .54 of the ceiling, against .7).
      - **What this does not show** (the caveat above): every factor gets a pair that shares it alone, and the method
        is told which inputs form each view. Brain images do not come with such pairs, and a global factor like
        brain size would sit in most of them.
    - **Correction, 2 Dec about 14:05:** "in the same setting (S8)" above is too strong. The data are S6's, but the
      loss is not. S6–S8 used the recipe's InfoNCE (codes on the sphere, τ .1) at widths 8 and 10. S10 used a
      Euclidean similarity at τ .2, at exactly one unit per shared factor. So S10 against S8 does not isolate the
      views. S11's control arms do.
- **Check S11: S10 with realistic overlap, and the control S10 lacked** (rules written 2 Dec about 14:05, before its
  code ran; the user asked for it). Code: `spectral/overlap_views.py`. Outputs: `spectral/s11/` and
  `s11_report.txt`.
  - **Why.** Two gaps in S10.
    - Brain regions do not come in pairs that share one factor. Brain size shows in every view, and a region holds
      several factors.
    - S10 changed the loss as well as the views (correction above).
  - **Set-up:** S10's, at coupling .4 only (S10 fails at .2 even in its best case), seeds 0–5. One change to the
    loss: a block's squared distance is averaged over its units. S10's one-unit loss is the special case, and the
    temperature per unit stays .2.
  - **Arms.** A block's width is the number of factors its pair shares, as in S10.
    - **global:** S10's fourteen views, each also reading brain. The pair for f shares {f, brain}; brain's pair
      shares brain alone. 13 units per set.
    - **regions:** each pair's two views read the same region {brain, f, n(f)}, each with its own noise, style and
      mixing, like a T1 and a FLAIR crop of one region.
      - n pairs brain–ventricle, ventricle–burden, burden–ventricle, thickness–temporal, temporal–thickness,
        lr–sulcal and sulcal–temporal. Brain's pair reads {brain, ventricle}.
      - 20 units per set.
    - **control at 7, 13 and 20 units:** two views that both read all seven factors (S6's views, nothing faint),
      one encoder per view. This is the usual setting with this loss, at S10's width and at each arm's.
  - **Readouts** as S10, on the code itself, before any step: complete, and the linear hold rule. A code passes when
    both sets do. For the control, set A is view a's code and set B is view b's.
  - **Rules,** per arm over 6 seeds: complete in at least 5 works, 3 or fewer fails, 4 is unresolved. The same for
    holds.
    - **Attribution:** an overlap arm's "works" counts as the views' doing only if its matched-width control fails
      the same count.
      - S10 against control 7 (S10's code before its step passed 6 and 6).
      - global against control 13.
      - regions against control 20.
    - If a control works, the loss and the width do it, and the arm says nothing about overlap.
  - **Described only:**
    - the block additive-noise step for global and regions: each block's residual on all earlier blocks, in the
      true causal order of the pairs' factors;
    - per block, each shared factor's kernel R² from the block, and the shared factors' R² of each unit;
    - per own part, its ratio to the ceiling;
    - the last values and the training loss.
  - **Expectation,** with low confidence throughout:
    - control 7 fails both counts: one 7-factor block still squeezes the children's own parts, as in S6–S8;
    - controls 13 and 20: complete fails, holds unresolved;
    - global works on both: brain has its own pair, so each 2-unit block needs only f besides brain;
    - regions: complete works, holds unresolved. A block again mixes a factor with a close relative, but three
      factors rather than seven.
  - **Read 2 Dec about 15:45** (`spectral/s11_report.txt`; the grid ran 14:07–15:42). **The views give completeness
    but not linear readability on the code itself; the loss alone gives neither.**

    | arm (units per set) | complete | holds | last | after the block step (described) |
    |---|---|---|---|---|
    | S10, one factor per pair (7) | 6 of 6 | 6 of 6 | .42–.46 | 6 and 6, last .53–.56 |
    | global (13) | **6 of 6, works** | **0 of 6, fails** | .22–.28 | **6 and 6, last .53–.56** |
    | regions (20) | **6 of 6, works** | **0 of 6, fails** | .20–.25 | 6 and 0, last .20–.22 |
    | control 7 | **0, fails** | **0, fails** | −.01 to .01 | — |
    | control 13 | **1, fails** | **0, fails** | .16–.22 | — |
    | control 20 | **0, fails** | **0, fails** | .05–.10 | — |

    - **Attribution:** S10 against control 7, both counts the views' doing. Global against control 13 and regions
      against control 20, completeness the views' doing; holds not attributable (arm and control both fail).
    - **Expectation:** control 7 right. Controls 13 and 20: completeness right; holds fail where I expected
      unresolved. Global: completeness right, holds wrong (0, not works). Regions: completeness right; holds fail
      where I expected unresolved.
    - **Reading.**
      - **S10's success came from its views, not its loss.** With both views reading all seven factors, the same
        loss at 7 units keeps the factors themselves at only .64–.83 (kernel R² from the code) and every own part
        below .7 of the ceiling but lr. The correction under S10 stands, and stage 111 (section 6) loses its
        simulated support (noted there).
      - **Overlapping views make every own part recoverable even with brain in every view and three factors per
        pair.** Each own part's kernel ratio is .84–1.0 (global) and .96–1.05 (regions), against .58–.84 for the
        controls at the same widths. The blocks hold their shared factors (.76–.97) and little else (.86–.97 of
        each unit explained by them).
      - **Linear readability needs more than overlap.** On the code itself no overlap arm holds. Where each block
        is its factor plus the global one (global), the block step (each block's residual on the earlier blocks,
        brain's own block first) brings all six to hold at .53–.56, as high as S10. Where blocks share a causal
        neighbour (regions), the step does nothing (.20–.22): a block holds a factor later in the order, so its
        residual on earlier blocks cannot isolate one own part.
      - **For real images:** the views would need pairs whose shared content is one structure plus global
        factors, and a known causal order to residualize in. Region crops that overlap in one structure would be
        the test; neighbouring structures in the same crop would put it in the regions case. That is a new
        project, not a run before January.
- **Check S12: the crops this bank allows** (rules written 2 Dec about 15:58, before its code ran; the user asked
  for it: "can we at least test it?"). Session multiview-crl-e0; multiview-crl-62 agreed the number. Code:
  `spectral/crop_views.py`, which imports `overlap_views.py`, `partial_views.py` and `bank_like_sim.py` unchanged.
  Outputs: `spectral/s12/` and `s12_report.txt`.
  - **Why.** S11 says linear readability came from views only where each pair shared one factor plus a global one,
    with a known causal order for the block step. Before building region crops on images, check whether the crops
    this bank's renderer allows are that case.
  - **What the bank allows** (`eval/synthetic/synthetic_dataset.py` with `reference/flags.txt`: identifiable
    ventricle, sulcal mode atrophy, temporal σ .18, local deformations not centred, clean content, fixed lesion
    position):
    - brain size, cortical thickness, the sulcal clefts and the left–right gradient move the cortex everywhere, so a
      crop with cortex in it shows all four;
    - the ventricle is read off the undeformed radius at the centre, so a central crop without cortex shows it alone;
    - the lesion sits at one white-matter spot beside the ventricles, so a crop around it shows burden. Its placement
      avoids CSF, so on the bank that crop also sees the ventricle a little; S12 leaves that out (the best case);
    - temporal atrophy is a bilateral bump at the inferior lateral cortex, so a temporal crop shows it with the four
      global factors.
  - **Set-up:** S11's, unchanged: coupling .4, reading noise .15 per view, 3 style inputs and its own mixing per
    view, 2,000 training and 3,000 test subjects, ordinary batches of 32, 20,000 steps, Adam 1e-3, S11's loss (a
    block's squared distance averaged over its units, τ .2 per unit), seeds 0–5. A pair is one crop seen in two
    modalities (views a and b); a block's width is the number of factors its crop shows.
  - **Arms.**
    - **crops:** ventricle {ventricle}, lesion {burden}, temporal {temporal, brain, thickness, sulcal, lr}, cortex
      {brain, thickness, sulcal, lr}: blocks 1, 1, 5, 4, 11 units per set.
    - **crops + whole:** the same four pairs and the whole-brain pair (both views read all seven) at 7 units: 18
      units per set. It asks whether crops added to the views the paper uses complete or straighten the code.
    - **control11, control18:** two whole views reading all seven, at 11 and 18 units (S11's control at each crop
      arm's total width).
  - **Readouts,** on the 3,000 test subjects per set, on the code itself, as S11: complete (every own part's kernel
    R² at least .7 of the readings' ceiling) and holds (the linear rule, last ≥ .40); a code passes when both sets
    do. Ceiling readings: one per factor and side, from the crop that shows it alone or, for the four global
    factors, the cortex crop; the whole view's in crops + whole and the controls.
  - **Rules,** per arm over 6 seeds, as S11: complete in at least 5 works, 3 or fewer fails, 4 unresolved; the same
    for holds. Attribution against the arm's width-matched control, as S11.
  - **Decision fixed now:** region crops on images are proposed only if a crop arm holds (works) and its control
    does not. A crop arm that is complete but does not hold adds nothing the chart does not already give (stages 96
    and 97), and the image version is not built.
  - **Described only:** each block's contents (as S11); each own part's linear R² and kernel ratio; the one block
    step these crops order causally, burden's block residualized on the ventricle's (burden's only parent), then
    the readouts again. No order exists for the rest: the cortex block holds brain, an ancestor of the local
    factors, and sulcal, a descendant of temporal.
  - **Expectation** (confidence moderate): crops complete (works) and holds fails (0–2 of 6), S11's regions case:
    the cortex block keeps thickness and sulcal with their parents. Crops + whole the same. Controls: complete 0–1,
    holds 0. The local step lifts burden's own part but not the code's last direction.
  - **Run:** `nice -n 10`, 6 jobs × 2 threads (about 35–40 minutes per crop run, 2 per control, by S11's timing).
  - **Restarted 16:53, no result lost.** The 16:01 start set torch's threads but not OpenMP, MKL or OpenBLAS.
    - Each worker opened about 20 threads, and the load rose to about 72 while the CPUs sat 84% idle in
      synchronization.
    - At 16:53 no run had finished, so nothing had been written.
    - The rerun sets `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to 2, as for every other
      parallel job here. The design and rules are unchanged.
  - **Read 2 Dec 17:50** (`spectral/s12_report.txt`; the rerun took 57 minutes). **The crops make the code complete
    but not linearly readable. Region crops on images are not proposed, by the decision fixed before.**

    | arm (units per set) | complete | holds | last |
    |---|---|---|---|
    | crops (11) | **6 of 6, works** | **0 of 6, fails** | .05–.12 |
    | crops + whole (18) | **6 of 6, works** | **0 of 6, fails** | .22–.32 |
    | control 11 | 3 of 6, fails | 0 of 6, fails | .22–.37 |
    | control 18 | 0 of 6, fails | 0 of 6, fails | .05–.12 |

    - **Attribution:** in both crop arms completeness is the views' doing. Holds is not attributable: the arms and
      their controls all fail.
    - **The local blocks are clean.** The ventricle's and the lesion's blocks each hold their factor at .96, with .95
      of their units explained by it. The cortex block holds brain, thickness and sulcal at .76–.82 and lr at .93.
      The temporal block holds temporal at .73–.74.
    - **What stays non-linear.** Each own part's linear R² in the crops arm: thickness .42, ventricle .50, temporal
      .51, sulcal .66, burden .69, brain .77, lr .93.
    - **The local step** (burden's block on the ventricle's) lifts burden's own part from .69 to .76 (.77 to .81
      with the whole pair). The code's last direction does not move.
    - **Expectation:** right for both crop arms. Control 11 was complete in 3 of 6, not the expected 0–1.
    - **Reading.**
      - On this bank the crops isolate the ventricles and the lesion cleanly. But the four global factors share every
        cortex crop, and the own parts of their children stay non-linear in the code: thickness given brain, and
        temporal through it.
      - The crops add completeness, which the chart already gives (stages 96 and 97), and not the linear readability
        the chart lacks at |C|.
      - S11's working case needs every factor to have a crop of its own, beside the global ones, with a known
        order. This bank's renderer does not allow that, and brains probably do not either.
- **Check S13: S12's crops at the correct dense size, one 7-unit code** (rules written 3 Dec about 10:26, before
  its code ran; the user asked for it: "also can we try to run it at the correct dense vector size?"). Session
  multiview-crl-e0. Code: `spectral/dense_crops.py`, which imports `crop_views.py`, `overlap_views.py`,
  `partial_views.py` and `bank_like_sim.py` unchanged. Outputs: `spectral/s13/` and `s13_report.txt`.
  - **Why.** S12's crop code had 11 units per set (18 with the whole pair) for 7 factors. The four global factors
    were counted twice, in a 5-unit temporal block and a 4-unit cortex block, and its controls matched those widths.
    The paper's question is at matched width, which under this Euclidean loss is |C| = 7. As in Yao et al.'s partial
    overlap, the global factors should get one block that the temporal and cortex crops share.
  - **The one change: one 7-unit code**, laid out as blocks ventricle 1, lesion 1, global 4 (brain, thickness,
    sulcal, lr) and temporal 1.
    - Each view's encoder writes only the blocks its crop shows: the ventricle and lesion crops their unit, the
      cortex crop the global block, the temporal crop the global block and the temporal unit, a whole view all
      seven.
    - Any two views of a subject that share a block are a positive pair on the units they share, with S11's loss on
      those units (a block's squared distance averaged over its units, τ .2 per unit); the loss is the mean over
      pairs, as in S12. So the temporal and cortex crops are also positives on the global block.
    - Everything else is S12's: the same views, mixings, data, seeds 0–5, 20,000 steps, Adam 1e-3, batches of 32.
  - **Arms.**
    - **dense crops:** S12's four crop pairs. The code per set is that side's ventricle and lesion units, the
      cortex view's global block and the temporal view's seventh unit: 7 units.
    - **dense crops + whole:** the same pairs and the whole-brain pair. The code per set is that side's whole view,
      7 units. It asks whether crop views beside the whole views fix the whole view's code at matched width.
    - **control 7:** two whole views at 7 units, through S12's `crop_views.run` unchanged.
  - **Readouts,** rules and attribution as S12: complete (every own part's kernel R² at least .7 of the readings'
    ceiling) and holds (the linear rule, last ≥ .40), both sets; per arm over 6 seeds, at least 5 works, 3 or fewer
    fails, 4 unresolved. Each dense arm is attributed against control 7.
  - **Decision fixed now:** region crops are proposed for images (as views beside the whole T1 and FLAIR, after
    January) only if a dense arm holds (works) and control 7 does not. Otherwise the crop idea stays dropped at
    both sizes.
  - **Described only:** each own part's kernel ratio and linear R²; each block's contents; the local step (burden's
    unit residualized on the ventricle's), then the readouts again; the loss; S12's arms beside these.
  - **Expectation** (confidence low): control 7 fails both (S11's control 7: 0 and 0, last about 0). Both dense
    arms complete (works) but do not hold (0–2 of 6), because the global block still mixes brain, thickness and
    sulcal as S12's cortex block did. Last about .05–.25 for dense crops and .10–.30 with the whole pair: above
    control 7 but under .40.
  - **Run:** `nice -n 10`, 6 jobs × 2 threads, with OpenMP, MKL and OpenBLAS capped at 2 (about 45 minutes, by
    S12's timing). A 30-step smoke run first.
  - **Started 10:27.** The smoke run passed: 8 positive pairs for dense crops, 25 with the whole pair, each on the
    units its two views share. Log `spectral/s13_run.log`; the report is written to `spectral/s13_report.txt` when
    the grid ends.
  - **Read 3 Dec 11:20** (`spectral/s13_report.txt`; the grid ran 10:27–11:20). **At the correct dense size the crops
    still give completeness but not linear readability, and the whole view does not inherit either. Region crops
    stay dropped at both sizes, by the decision fixed before.**

    | arm (7 units per set) | complete | holds | last |
    |---|---|---|---|
    | dense crops | **6 of 6, works** | **0 of 6, fails** | .03–.04 |
    | dense crops + whole (read on the whole view) | 0 of 6, fails | 0 of 6, fails | .03–.04 |
    | control 7 | 0 of 6, fails | 0 of 6, fails | −.01 to .01 |

    - **Attribution:** dense crops' completeness is the views' doing (control 7 fails). Holds is not attributable.
    - **The shared global block works as designed.** It holds brain, thickness, sulcal and lr at .79–.95, and they
      explain .90 of its units, as S12's cortex block did. The ventricle and lesion units hold their factors at .96.
    - **The temporal unit holds temporal at only .39.** What the temporal crop shares beyond the global block is not
      one clean unit.
    - **Linear readability is worse than at S12's 11 units:** thickness .27 (S12 .42), ventricle .44 (.50); weakest
      direction .03–.04 (.05–.12).
    - **With the whole pair, the whole view's 7 units hold the global factors but not the local ones.** Brain is at
      .92 of the ceiling and lr at .96, but the ventricle's own part is at .62 and burden's at .71. The crop terms do
      not carry the clean one-factor blocks over to the whole view.
    - **Expectation:** right for dense crops (complete, not holding) and control 7. Wrong for dense crops + whole: I
      expected it complete; it was complete in 0 of 6.
- **Check S14: why stage 115b's kernel and linear block tests disagree on NfL** (rules written 3 Dec about 15:30,
  before its code ran; the user approved: "yes let's do 1 and 2"). Session multiview-crl-e0.
  - Code: `causal/stage115/power_check.py`, which imports `block_graph.py`'s tests and PC unchanged. Outputs:
    `causal/stage115/s14.json` and `s14.txt`. CPU only, synthetic, no ADNI data.
  - **Why.** On ADNI the linear block test links the image to NfL (16-unit code: .54 and .56 of subsamples), and the
    kernel test never does. Two explanations fit:
    - **(P) power:** a weak monotone link that the linear test detects and the kernel test misses at 456 rows with
      multi-dimensional conditioning sets;
    - **(S) spurious:** no link, but NfL and the image both depend on age non-linearly. Conditioning on age linearly
      leaves an image–NfL dependence that the linear test reports and the kernel test, which conditions
      non-linearly, removes.
  - **Generator** (ADNI-shaped):
    - 456 rows, the size of 115b's subsamples. The nine tabular nodes follow stage 115's tabular graph: age → NfL,
      age → GFAP, education → MMSE, APOE4 → p-tau217, APOE4 → Aβ42/40, p-tau217 → Aβ42/40, NfL → p-tau217,
      p-tau217 → GFAP, p-tau217 → MMSE, NfL → GFAP, GFAP → MMSE. Coefficients .3–.4, unit noise; sex and APOE4
      discrete.
    - A 14-unit image block, a random orthogonal mix of six latents: age (strong), sex, MMSE's parent, a disease
      latent and two free ones, plus noise. Then normal scores, as in 115b.
    - Scenarios, 20 draws each:
      - **P0–P3:** age effects linear; image → NfL through the disease latent at γ = 0, .1, .2, .3.
      - **S1, S2:** γ = 0; NfL = exp(κ·age) and the image's age latent = age + κ·age², at κ = .5 and 1.0.
      - **PS:** γ = .2 with κ = 1.0.
  - **Readout:** f, the share of draws whose PC graph (causal-learn PC with the block test, α .01, background
    knowledge on, as 115b) has image adjacent to NfL. Per test and scenario. Image–age and image–MMSE are described
    as sanity checks.
  - **Rules:**
    - **(P) holds** if some γ gives a linear f of at least .5 and a kernel f of at most .1.
    - **(S) holds** if S2 (κ 1.0) gives a linear f of at least .3 and a kernel f of at most .1.
    - Verdicts: power only, spurious only, both (the check cannot decide; a real-data check with age entered
      non-linearly would), or neither.
  - **For the paper:**
    - **If (P) only:** the linear NfL link stands, with the caveat that the kernel test is underpowered here.
    - **If (S) holds:** the NfL link is not claimed.
  - **Expectation** (confidence low): (S) holds. NfL rises steeply with age, and linear conditioning cannot remove
    that. (P) may also hold at small γ.
  - **Read 3 Dec 15:40** (`causal/stage115/s14.txt`; the run took 15:30–15:39). **Verdict: spurious only.**

    | scenario | γ | κ | linear f(NfL) | kernel f(NfL) |
    |---|---|---|---|---|
    | P0 | 0 | 0 | .00 | .00 |
    | P1 | .1 | 0 | .10 | .05 |
    | P2 | .2 | 0 | .45 | .35 |
    | P3 | .3 | 0 | .85 | .90 |
    | S1 | 0 | .5 | .00 | .00 |
    | S2 | 0 | 1.0 | **.30** | **.00** |
    | PS | .2 | 1.0 | .75 | .40 |

    - **(P) does not hold.** The kernel test detects a real monotone link about as often as the linear test.
    - **(S) holds.** With no link but a strong non-linear age dependence in both NfL and the image, the linear test
      links them in 30% of draws and the kernel test never does. With a real link it adds a spurious part on top (PS:
      .75 against .40).
    - Sanity checks: image–age 1.00 for both tests; image–MMSE .80–.95.
    - Expectation: (S) right; (P) "may also hold" wrong.
    - **Reading for ADNI.** Stage 115b's kernel test would have found a real image–NfL link of moderate strength, and
      found none; the linear test's .54–.56 fits non-linear age confounding. The stage 115 autoencoder comparison
      agrees: an untrained encoder links NfL linearly (.42–.48).
    - **The NfL link is not claimed.** Linear-test biomarker links on ADNI need the kernel test, or age entered
      non-linearly, before they mean anything.
- **Check S15: is the kernel test calibrated as stages 115b, 117 and 117b run it?** (rules written 3 Dec about 23:55,
  before its code ran; the user asked "are you sure the kernel independence test is run correctly? usually it took
  me a very long time to run it in the past"). Session multiview-crl-e0.
  - Code: `causal/stage117/kci_check.py`; outputs `kci_check.json` and `kci_check.txt`. CPU only, synthetic, no
    ADNI data.
  - **Why it is fast:** stage 117's part B is about 8,000 single tests, not a search. One test at 570 rows takes
    0.02 s marginally and 0.19 s given age (spline) and sex, on one thread (measured 3 Dec, 23:54). causal-learn's KCI
    defaults to a gamma approximation of the null, with no permutations or kernel-width fitting. Searches are slow:
    115b's kernel PC took about 16 CPU-hours.
  - **The test as run:** `block_graph.kernel_p`, i.e. KCI_UInd / KCI_CInd with median-heuristic widths and causal-learn's
    other defaults (gamma approximation, no GP), on normal scores.
  - **Null draws** (X ⫫ Y, or X ⫫ Y given Z), 300 per condition, at 570, 456 and 163 rows:
    - marginal: X has 14 columns (four latents mixed, plus noise); Y is one independent column;
    - conditional: age and sex; X's 14 columns depend on age non-linearly (squares, exponentials, sines) and on sex;
      Y = exp(age) + noise; Z = the spline of age and sex, as in stage 117.
  - **Agreement:**
    - marginal, 456 rows, 100 null and 100 dependent draws: the gamma p-value against KCI's own statistic with 1,000
      permutations;
    - conditional, 456 rows, 60 null and 60 dependent draws: the gamma p-value against causal-learn's slower spectral
      null (`approx=False`, 5,000 draws).
  - **Rules:**
    - **calibrated** if the rejection rate is at most .025 at α .01 and at most .08 at α .05 in every condition
      (95% upper bounds for 300 draws at the nominal rates);
    - otherwise **liberal**, naming the conditions;
    - **agreement holds** if the two p-values give the same decision at .01 in at least 95% of draws and their
      Spearman correlation is at least .9, for each comparison.
  - Described: the rejection rates at α .05; power of the conditional test against Y = exp(age) + γ·(an X latent) +
    noise, at γ .15 and .3, beside the safe linear test with the same Z.
  - **Expectation** (confidence low): the marginal test is calibrated; the conditional one is near nominal, possibly a
    little liberal at 570 rows with a non-linear Z.
  - **Read 3 Dec about 23:59** (`causal/stage117/kci_check.txt`; 2,320 tests in 93 s on 8 processes). **Verdict:
    calibrated.**

    | null condition | rows | rejects at α .01 | at α .05 |
    |---|---|---|---|
    | marginal | 570 / 456 / 163 | .013 / .020 / .020 | .047 / .050 / .063 |
    | given age (spline) and sex | 570 / 456 / 163 | .017 / .017 / .017 | .047 / .057 / .063 |

    - Within the rule everywhere, but a little above nominal at α .01 (1.3–2.0% against 1%). A p-value just under .01
      is weak evidence; stage 117's B1 p-values (1e-3 to 6e-5, code) are far below that.
    - **Agreement holds:** the gamma p-value gives the same decision at .01 as 1,000 permutations of KCI's own
      statistic in 98% of draws (Spearman 1.00), and as causal-learn's slow spectral null in 100% (Spearman .94).
    - **Power** given age and sex at 456 rows (p < .01): γ .15, kernel .63 and linear .22; γ .3, kernel 1.00 and
      linear .96.
    - Expectation: right (near nominal; the slight excess is at every size, not only 570).
    - **So stage 117's kernel tests ran as intended, and fast for a reason:** single tests at 570 rows or fewer with
      the gamma null, about 0.02 s marginal and 0.2 s conditional. The slow parts are searches (115b's kernel PC,
      about 16 CPU-hours; 117b's kernel FCI).
- **Check S16: do the batch's negatives decide which own parts InfoNCE keeps?** (rules written 7 Dec about 18:15,
  revised about 18:25 and cut to this core about 18:35, all before its code ran and before any result. The user said
  "Write the rules"; then, after "the problem is that in real life we can't train witha. batch size of 2000 if we
  are working with 3D MR images", "Yes, amend S16"; then, after "is this really a good plan? what are we even trying
  to do? seems slightly overcomplicated", "Yes, cut it down".) CPU only, synthetic, no ADNI data. Code, not written
  yet: `spectral/resolution_sim.py`, which imports `bank_like_sim.py` and `spectral_sim.py` unchanged. Outputs:
  `spectral/s16/` and `spectral/s16_report.txt`.
  - **The question.** S6 showed that tight coupling loses the children's own parts (width 10: s = .8 complete in 6
    of 6, s = .4 in 1, s = .2 in 0). Is that because the batch's negatives never need them? With the roots alone, an
    anchor has under one negative within the cross-view noise at batch 32 and tens at 2,048 (rough). S6b's batch 256
    could not say: it was confounded by epochs (2,560 against 320 over 2,000 subjects) and lost every part.
  - **Why it matters.** If the negatives decide, T2's mechanism is measured rather than argued, a general claim
    follows (what InfoNCE keeps is set by how near its negatives are), and a 3D trainer, who cannot use large
    batches, knows the lever: more or nearer negatives at a small batch. If not, the resolution story is dropped.
    The paper does not need this check; T2 stays frozen as an argument either way.
  - **Setting, S6's unless stated:** the bank's SCM; reading noise .15 for every factor in both views (burden in T1
    included); 3 style inputs; mixing seeds 300 and 301; MLP (256, 256); Adam 1e-3; τ .1 on the sphere; 20,000
    steps; width 10; seeds 0–5; the same 3,000 test subjects (seed 20,005). Every step draws new subjects from the
    run's own generator (seed 40,000 + seed), so no subject is seen twice and nothing can be memorised.
  - **Arms:**
    - **batch 32:** InfoNCE over 32 subjects (31 negatives).
    - **batch 2,048:** InfoNCE over 2,048 subjects (2,047 negatives). A probe only: a 3D trainer cannot run it.
    - **queue:** batches of 32. Each view's keys come from a momentum copy of its encoder (m .99, no gradient), and
      the negatives are the batch's other 31 keys plus the 2,016 keys before them (one queue per view), 2,047 in
      all. It has batch 32's samples per step and batch 2,048's negatives, and a 3D trainer can run it.
    - Every code is standardized over the batch it was computed in, as now; queued keys keep that standardization.
  - **Cells:** all three arms at s = .4; batch 2,048 and the queue also at s = .8, to check that they do not break
    training. 30 runs.
  - **Readout,** S6's unchanged: an own part is kept when the code's kernel R² is at least .7 of the readings'
    ceiling in both views, and a code is complete when it keeps all 7.
  - **Before any run:** with S6's fixed training set in place of fresh draws, batch 32 must reproduce S6's
    `ordinary_w10_s0` (s = .4): every kernel R² and the complete flag within 1e-6, on 2 threads as it ran. Tests:
    fresh draws differ between steps and repeat under one seed; the queue with m = 0 and an empty queue gives batch
    32's loss value; no queue holds the current batch's keys.
  - **Rules** (complete codes out of 6):
    - **S16-0, nothing breaks.** At s = .8, batch 2,048 and the queue are each complete in at least 5 of 6. An arm
      that fails this is not read at s = .4.
    - **S16a, memorisation?** Batch 32 at s = .4 complete in at least 4 of 6: S6's failure was memorisation, not
      the negatives, and S16b is not read. Complete in at most 2 of 6: go on to S16b. 3 of 6: unresolved, and S16b
      is read with that caveat.
    - **S16b, do the negatives decide?** At s = .4:
      - **negatives decide** (works): batch 2,048 and the queue each complete in at least 4 of 6, and each in at
        least 3 more than batch 32;
      - **they do not** (fails): batch 2,048 complete in at most 1 more than batch 32;
      - **samples or stale keys:** batch 2,048 as in "works" but the queue in at most 1 more than batch 32. One
        split arm (batch 2,048 cut into sub-batches of 32; 6 runs, rules written before it runs) then says which;
      - otherwise unresolved.
  - **Described only:** each own part's ratio to its ceiling; the linear hold rule; the training loss; time per run.
  - **Expectation** (confidence low): S16-0 holds. Batch 32 stays incomplete (S2: finite data alone lost nothing).
    S16b "negatives decide": batch 2,048 and the queue 4–6 of 6 against batch 32's 0–2. The risks are τ .1 against
    2,047 negatives, and stale keys.
  - **What follows** (each needs its own rules and the user's OK):
    - Negatives decide: does the queue, or a memory bank, keep the own parts on a fixed set of ADNI's size (1,121
      training subjects), where the image bank's queue memorised? Does the cut-off follow a rule in batch size and
      coupling?
    - Memorisation: the 3D lever is augmentation (per-view jitter removed memorisation on the image bank).
    - They do not: the resolution story is dropped; reading noise or learning order is what is left.
    - Set aside until then, from the earlier drafts: code batches at 400 to 20,000 subjects, less reading noise,
      label-free signals, width 8, the curve over batch sizes.
  - **Run:** not started; the code and the run need the user's OK. CPU on the PC, `nice -n 10`, 6 jobs × 2 threads
    (OpenMP, OpenBLAS and MKL capped at 2), never beside a report audit; check `ps` and section 6's tail first. One
    batch-2,048 run is timed alone first. Probably 1–2 hours in all.
  - **7 Dec about 22:15: the user's OK ("okay let's try s16"); built and started by a desktop session.** Written
    before any result:
    - Code `spectral/resolution_sim.py` (md5 a9b866ef6e97…), launcher `spectral/run_s16.sh` (cc4bb2d46a60…). They
      import `bank_like_sim.py` and `spectral_sim.py` unchanged (git shows no edit).
    - Tests `spectral/test_resolution_sim.py` (3f0cb1b28554…): 7 pass, the rules' three among them.
      - Fresh draws differ between steps and repeat under one seed.
      - With m = 0 and an empty queue, the queue gives batch 32's loss (13.281633 both).
      - No queue holds the current keys, and the queue reaches 2,047 negatives at step 63.
    - **Choices the rules left open:**
      - The queue fills from empty over the first 63 steps (no random starting keys).
      - Keys come from the momentum copies, updated before each step's keys (MoCo's order). The current keys join
        the queue after the step. The online encoders are read.
      - If the queue fails S16-0 while batch 2,048 holds, S16b reads batch 2,048 alone: "they do not" if it is at
        most 1 more than batch 32, otherwise unresolved.
    - **Added, described only (no rule changes): did each code train?** A 300-step smoke run of the queue was
      already complete, but the untrained networks are not. A little training completes the code; long training at
      tight coupling then loses own parts (S6). So completeness alone cannot tell a trained code from one that
      barely trained, and an arm that learns slowly (the queue) could pass S16b for that reason.
      - So every code also reports its views' agreement on the 3,000 test subjects: top-1 retrieval of each
        subject's other view among all 3,000, and InfoNCE on test batches of 32.
      - Each seed's untrained network (the floor every arm starts from) is read the same way: 12 floors, at s = .4
        and .8.
      - S16b's "works" is to be read beside these numbers.
    - **Smoke timing** (2 threads, alone): batch 2,048 about 52 ms a step (about 17 minutes a run); batch 32 and the
      queue about 1 minute; the readout about 5 s.
    - **The report check.** The report was checked on 42 tiny runs (5–30 steps) in the scratchpad.
      - Their arms' values mean nothing at that length and are not read.
      - The 12 floors there are the run's own, since they do not depend on training, so they have been seen: 0 of 6
        complete at s = .4 and at s = .8, top-1 .000, test loss 12.5.
    - `run_s16.sh` runs, in order:
      1. the replica (no run if it fails);
      2. one batch-2,048 run alone;
      3. the grid (30 runs and 12 floors, 6 jobs × 2 threads);
      4. `spectral/s16_report.txt`.

      Its log is `spectral/s16_run.log`.
    - **22:17: the replica passes, exactly.** All 28 kernel R² values match S6's `ordinary_w10_s0` (largest
      difference 0), the complete flag matches (False, as in S6), and the loss trace is identical (44 s on 2
      threads). The timed batch-2,048 run follows.
    - **22:34: the timed run took 1,022 s alone; the grid started.**
    - **23:02: the grid's six workers had been pinned to two physical cores; their affinity was widened.**
      - Every worker's two threads were allowed only CPUs 0/8 and 1/9, so 12 threads shared two of the eight
        cores. Each worker ran at about .67 of a CPU while the PC sat 74% idle.
      - `taskset -a -p -c 0-15` on each worker fixed it mid-run: each now uses about 2 CPUs. Where a thread runs
        changes no result.
      - A fresh probe (pool children and standalone; default, `KMP_AFFINITY=disabled` and `OMP_PROC_BIND=false`)
        showed no pinning, so the cause is unknown.
      - Expected: the first six runs end about 23:30, the rest about 00:00.
  - **Outcome, 8 Dec 00:43 (`spectral/s16_report.txt`, md5 a71c8da2…): S16a reads "memorisation"; S16b is not read.**
    - S16-0 holds: at s .8 batch 2,048 and the queue are each complete in 6 of 6.
    - S16a: batch 32 at s .4 on fresh subjects is complete in 6 of 6 (S6 on 2,000 fixed subjects: 1 of 6). So S6's
      failure was memorisation of a finite training set, not too few negatives. As the rules say, S16b is not read
      (batch 2,048 and the queue were also 6 of 6 at s .4, described only).
    - Described: the floors are 0 of 6 at both scales; every trained arm's own-part ratios are .84–.97 against the
      floors' .42–.89. Top-1 over 3,000 test subjects: s .4 batch 32 .41, batch 2,048 .50, queue .42; s .8 batch
      2,048 .86, queue .80. The linear hold rule held in at most 1 of 6 in every arm.
    - This went against the expectation (batch 32 incomplete). Not yet carried into section 1 or CLAIMS.
  - **8 Dec about 08:35: how the fixed set loses the parts, traced (described only; no rule; written after the
    values were seen).** The user asked how a small training set drops own parts. `spectral/memorisation_trace.py`
    (md5 2b352c71…) reruns S6's batch-32 code (s .4, width 10) on the fixed 2,000 subjects and on fresh draws, seeds
    0–2, read at 7 checkpoints; the last equals the stored S6 and S16 runs exactly. Table: `spectral/s16_trace.txt`.
    - Both arms are complete by step 1,000 (3 of 3) and identical until about step 2,000.
    - Fixed set: the training subjects' top-1 among 2,000 climbs to .96, above the about .56–.58 that shared content
      allows (nearest neighbour on the views' noisy readings), so the pairing uses each view's own fixed noise and
      style. New subjects' InfoNCE is lowest at step 4,000 (.83) and then rises to 1.58; their top-1 falls from .30 to
      .16. Every part falls with it, roots included (brain .97 to .76), the children's own parts from about .87 to
      .67–.75; complete 3 of 3 up to step 12,000, 0 of 3 at 20,000.
    - Fresh draws: training and new-subject curves coincide; the own parts keep rising to .88–.94; complete throughout.
    - Reading: memorisation blurs the whole code on new subjects, and the thinnest slices (own parts, ceiling .82
      against .98 for roots at s .4) cross .7 first. Stopping at the held-out InfoNCE minimum, a label-free signal,
      would have kept all three complete here. Three seeds, one coupling level, simulation only.

