# Stage 104: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 4096–4249 of `HANDOFF_archive_20261210.md`).
It holds Stage 104, Stage 104 B.
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 104: an exogenous chart, the wide code's mutually independent directions at |C| (no training; rules written 1 Dec about 17:10, before any of its results; the user asked for it)

- **Why.** In a causal model the own parts (the exogenous noises) are mutually independent. The wide 10-unit codes
  already hold them in linearly readable form (19 of 20 pass the linear rule), but a chart at exactly |C| = 7 is
  linearly readable in only 6 of 10 (stage 97). The best linear compression to 7 units, PCA, never holds (C13).
  - If the own parts sit in a 7-dimensional linear subspace of the wide code's shared variates, the subspace whose
    coordinates are mutually independent should be that one. It can be found without labels.
  - The chart into those coordinates is linear, so the own parts would read linearly at |C| by construction.
- **Codes:** stage 97's ten 10-unit codes (seeds 66–75), read-only from their pool exports and bundles.
- **The exogenous chart.**
  - Step 1 as `chart_check` (`shared_variates`, rng 0).
  - Then W: 7 orthonormal directions of the variates, shared by the two views. W minimizes the summed pairwise HSIC
    (Gaussian kernel, width 1, mini-batches of 400) among the 7 projected coordinates on the fitting subjects.
  - 5 restarts. The one with the lowest dependence on the held-out training subjects is kept (no labels).
  - The code read out: each view's test variates times W.
- **Readout,** for each view on the 1,000 test subjects, as stage 96: the hold rule's linear readout (last value and
  ventricle–burden worst) and its kernel ridge twin.
- **Rules:**
  - **X1, linear readability at |C|.** The exogenous chart passes the linear hold rule (both values ≥ .40 in both
    views) in at least 8 of 10: works. In 6 or fewer (the standard chart's count): fails. 7: unresolved.
  - **X2, it keeps the content.** Read non-linearly, complete in at least 9 of 10: works. 7 or fewer: fails. 8:
    unresolved.
- **Described only:**
  - PCA to 7 directions on the same variates (the best linear compression);
  - stage 97's standard 7-unit charts (6 of 10 linear, 10 of 10 non-linear) and 8-unit charts (8 of 10 linear);
  - each exogenous coordinate's largest correlation with any single own part (the own parts are Gaussian, so a
    rotation within the subspace is not identifiable);
  - the dependence reached.
- **Expectation: X1 unresolved, 6–8 of 10; X2 works.** Confidence is low. If the own parts spread partly over the
  wide code's curve directions, a 7-dimensional linear projection loses some of them.
- **Files:** `causal/stage104/exogenous_chart.py`; outputs `causal/stage104/exogenous.json` and `exogenous.txt`.
- **Changed 1 Dec about 17:35, before any stage 104 result: the dependence measure.** A code check on made-up data
  (7 independent Gaussian sources plus 3 large-variance curves of them, whitened and rotated) found HSIC too flat.
  - With HSIC, the true subspace's held dependence was .0054 against the fits' .0057–.0067. The fits recovered the
    sources' span at only R² .05–.41.
  - The replacement is a cross-cumulant contrast, the sum of squared cross-cumulants: E[yᵢyⱼ²], the fourth-order
    κᵢᵢⱼⱼ and κᵢᵢᵢⱼ, and E[yᵢyⱼyₖ]. All of these vanish for independent coordinates. It recovered the span at R²
    .94–.96 in two of five restarts. Its held contrast told those restarts apart from the stuck ones without labels
    (.68–.74 against 1.46–1.88). PCA recovered nothing (.00).
  - So: the cross-cumulant contrast, full batch on the fitting subjects, 1,500 Adam steps per restart, and 10
    restarts with the lowest held-out contrast kept. Rules X1 and X2 are unchanged.
- **Read 1 Dec about 17:20** (`causal/stage104/exogenous.txt`, `exogenous.json`; all ten codes). **Both rules
  fail.**
  - **X1:** the exogenous chart holds linearly in 0 of 10 (the standard 7-unit chart: 6).
  - **X2:** it is complete read non-linearly in only 5 of 10 (the standard chart: 10).
  - **Described:**
    - Its linear last value is about 0 in every code (−.02 to .17), while the ventricle–burden worst stays .35–.60.
      So the most independent 7-dimensional subspace drops a whole own-part direction.
    - PCA to 7 holds in 0 of 10, as expected.
    - Each exogenous coordinate correlates at most .19–.72 with any single own part.
    - The restarts' held contrasts range .67–2.1; the kept ones .67–1.04.
  - **Expectation** (X1 unresolved at 6–8, X2 works): wrong on both.
  - **Post hoc check, described only** (`causal/stage104/oracle_contrast.py`; `oracle.txt` and `oracle.json`, read
    17:38). It runs on the second 500 test subjects. It compares the chosen subspace with an oracle that needs
    labels: the span of the own parts' regression on the variates, fitted on the first 500.
    - **A passing 7-unit linear chart exists.** The oracle holds by the full rule in 8 of 10 codes; all 10 variates
      hold in 9 on these subjects. Its T1 last value is .38–.61, against .37–.62 for the whole code.
    - **The oracle is not independent, even on its best axes.** Rotated within its span, its contrast is 1.10–1.42.
      - That is above the 95th percentile of an exact-independence null (.60–.82) in 10 of 10 codes.
      - It is also above the chosen subspace's .69–1.09 in 10 of 10. Taking the oracle's best restart on the test
        subjects themselves, it is still above in 9 of 10.
    - **Independence still carries signal:** the rotated oracle is below every rotated random subspace (1.31–6.28)
      in 9 of 10 codes.
    - **The chosen subspace drops the root.** The brain's own part reads at R² .02–.45 from it, against .94 from the
      oracle. It is the worst-read own part in 9 of 10 codes; thickness is in the tenth.
  - **Reading.**
    - On the bank's codes the own parts are not an independent linear subspace. A child's linear direction carries
      curves of its parents (the leaky ReLU's kink), which are uncorrelated with the parent but depend on it.
    - So a linear subspace that holds the root beside its descendants cannot be independent. The cheapest route to
      independence drops the root, which every curve depends on.
    - This is the coupling problem again, seen from the chart. A linear chart cannot separate a child's own part
      from its parent's curve; a non-linear chart can, which is arm B.
    - **Added after this check and before any arm B result (a prediction, not a rule):** if arm B's penalty is too
      strong, the brain's own part is the first it gives up.

### Stage 104 B: an HSIC chart, stage 97's 7-unit chart plus an independence penalty on its units (no encoder training; rules written 1 Dec about 17:45, before any of its fits; the user asked for it)

- **Why.** Stage 104's linear exogenous chart failed. Its diagnostic suggests that the code carries the own parts
  partly non-linearly, so no linear projection makes them independent.
  - The standard 7-unit chart is non-linear and already complete (10 of 10).
  - An independence penalty on its units should move them away from the factors, which depend on one another
    causally, and towards the own parts, which are independent.
  - Independence alone does not identify a non-linear map (Hyvärinen & Pajunen 1999). Whether the rebuild and the
    MLP's simplicity keep the chart near the own parts is the empirical question.
- **Codes:** stage 97's ten 10-unit codes (seeds 66–75), from their pool exports and bundles, read-only.
- **The chart:** `chart_check`'s steps 1 and 2, unchanged:
  - the shared variates (rng 0);
  - the MLP encoder 10 → 128 → 128 → 7 and its decoder;
  - AdamW, batches of 256, early stopping (patience 300, at most 4,000 epochs), and 5 restarts;
  - on the same GPU as stage 97.
- **What is added:** each batch's rebuild loss gets λ times the summed pairwise HSIC of the 7 units.
  - Each unit is standardized within the batch. The kernel is Gaussian with width 1, and the estimator is the biased
    one.
  - Early stopping and the kept restart both use the held-out total: the rebuild loss plus λ times the HSIC over all
    held rows.
- **λ, calibrated without labels before any fit:**
  - λ₁ is the median over the ten codes of: the standard chart's kept held-out rebuild loss, divided by its units'
    mean batch HSIC (20 batches of 256 training rows). At λ₁ the penalty starts at about the rebuild loss.
  - Arm B1 uses λ₁. Arm B2 uses 10 λ₁.
- **Code check, before the arms:** at λ = 0 the new fit reproduces stage 97's s66 chart: the same five restart
  losses, and the same test codes to 1e-5.
- **Readout:** as stage 97 (stage 96's `readouts` on the 1,000 test subjects, both views).
- **Rules, per arm, as stage 104's:**
  - **X1, linear readability at |C|.** At least 8 of 10 hold linearly: works. 6 or fewer: fails. 7: unresolved.
  - **X2, it keeps the content.** At least 9 of 10 are complete read non-linearly: works. 7 or fewer: fails. 8:
    unresolved.
  - The idea works if an arm passes both. Two arms are tried, so a pass by one alone is weaker evidence.
- **Described only:**
  - which codes flip against the standard chart;
  - the units' HSIC on the test subjects and the rebuild loss, each beside the standard chart's;
  - each unit's largest correlation with a single own part and with a single factor (do the units look like own parts
    or like factors?).
- **Expectation:** B1 has X1 at 7–8 (unresolved or works) and X2 works. B2 has X1 the same or higher, with X2 at risk.
  Confidence is low.
- **Files:** `causal/stage104/hsic_chart.py`. Outputs: `causal/stage104/hsic_calibration.json`, `hsic_check.txt`,
  `hsic_b1.json` and `.txt`, `hsic_b2.json` and `.txt`.
- **Calibration and code check, 1 Dec 17:33–17:37, before any arm's fit:**
  - **Calibration:** the ratios of held-out rebuild loss to batch HSIC run .018–.21 over the ten codes. So λ₁ =
    .0485 and B2 uses .485.
  - **Code check: passes.** At λ = 0 the s66 fit reproduces stage 97's five restart losses and test codes exactly
    (gap 0).
  - Both arms were started at 17:37 (`causal/stage104/run_hsic.sh`).
- **Read 1 Dec 18:20** (`hsic_b1.txt`, `hsic_b2.txt`, `hsic_verdict.txt`; all ten codes in both arms). **No arm passes
  both rules.**

  | arm | X1, linear holds | X2, complete | units' HSIC, test | rebuild mean, test |
  |---|---|---|---|---|
  | standard chart (stage 97) | 6 | 10 | .084–.292 | .0036–.0182 |
  | B1, λ .0485 | **6: fails** | **10: works** | .005–.009 | .0037–.0188 |
  | B2, λ .485 | **0: fails** | **10: works** | .001–.006 | .0048–.0198 |

  - **Described:**
    - B1 flips two codes against the standard chart, one each way: s73 now holds, s71 now fails.
    - B2's last values fall to .01–.39.
    - Both arms bring the units close to independence at almost no rebuild cost. The noise floor for 7 independent
      units on these rows is about .004.
    - The units match single own parts less well than before: the mean best |corr| is .55–.65 in B1 and .43–.60 in
      B2, against .63–.71 for the standard chart. They also match single factors less well: .52–.59 and .38–.50,
      against .59–.73.
  - **Expectation** (B1: X1 7–8, X2 works; B2: X1 the same or higher, X2 at risk): X2 right in both arms. X1 wrong in
    both, and in B2 in the opposite direction.
  - The brain prediction is not tested: B2 lost no content.
  - **Reading.**
    - Independent and complete units are easy to reach, but they are not the own parts. A rotation of the own parts
      would read linearly at about 1. These units read no better than the standard chart (B1), or much worse (B2).
    - The harder the penalty pushes towards independence, the more non-linearly the units carry the own parts. That
      is non-linear ICA's non-identifiability in practice (Hyvärinen & Pajunen 1999; Locatello et al. 2019).
      Independence and completeness together leave a large family of charts, and the MLP does not pick the own parts
      from it.
    - With stage 104's linear arm: on this bank, independence finds no exogenous coordinates, linear or non-linear.
      An identifiability route with an extra ingredient is needed: views that overlap in part, sparse mixing,
      environments or interventions.
    - The practical answer stays the wide code, or the chart at |C| + 1.

