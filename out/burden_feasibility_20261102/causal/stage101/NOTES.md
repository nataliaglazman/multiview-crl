# Stage 101: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 3881–3955 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 101: does a worst-direction prediction gap point at what a matched-width code lost? (no training; rules written 1 Dec about 16:00, before any of its results; the user agreed to it)

- **Why.** Codex (another assistant the user consulted) proposed a training term for matched width.
  - Each view's code predicts fixed features of the other scan, taken from a frozen reference.
  - The directions the code predicts worst, compared with what the reference itself achieves across scans, get
    extra weight, so the code keeps weak content once the strong anatomy is learned.
  - Close relatives failed: the sufficiency term (stage 77, 0 of 10), the same on frozen targets and a frozen
    backbone (stage 80, 0 of 3), and a weakest-local-direction loss checked offline (stage 72, AUC .67–.72). Each
    time the largest shared direction a code missed was mostly strong factors, their curves or (probably) the
    lesion's shift, not the lost own part.
  - So before building the term, this checks offline whether its gap points at what failing codes lose. A loss can
    only push on a signal that is there.
- **Codes.** Stage 95's fifteen 8-unit codes of the frozen recipe on the main bank, from their bundles (the 1,000
  test subjects): 8 hold (s2, 3, 5, 6, 10, 11, 12, 13) and 7 fail (s42, 4, 7, 8, 9, 14, 15).
- **References,** each scan's features for the same subjects, fixed and label-free:
  - R1, image summaries. For the scan and for its normative residual, the mean over each block of a 4 × 4 × 4 grid
    of 16³-voxel blocks inside the population mask. Also the residual's SD in each block, and its quantiles .01, .1,
    .5, .9 and .99 over the mask.
  - R2, an untrained network: the recipe's architecture at the 8-unit s42 run's initialization, its TailCode
    statistics filled from training subjects (`causal_bundle.py --untrained --features pooled`). 448 pooled features
    per view.
  - R3, a positive control (described only): a complete 10-unit code, stage 97's s66.
  - Each reference is cut to its top 64 principal components (R3: its 10 units).
- **The measure,** for each code and view:
  - Targets: the other scan's reference components, whitened, so every direction counts alike.
  - The ceiling predicts them from this scan's reference components; the code predicts them from its 8 units. Both
    use stage 96's kernel ridge (RBF; penalty and width by 3-fold CV inside each of 5 folds). Linear ridge is
    described.
  - Along a target direction, the gap is the ceiling's R² minus the code's. The worst gap is the largest over all
    directions (the top eigenvalue of the difference between the two residual covariances), at direction u*.
  - A direction the scans do not share has a ceiling near 0, so it cannot carry a large gap. The worst gap therefore
    falls among the reliably shared directions, as the proposal asks.
  - A code's score is the mean of its two views' worst gaps.
- **Rules,** for R1 and R2 separately:
  - G1, the reference carries the weak content: its components alone hold all seven own parts by the hold rule
    (own-parts spectrum's last value and ventricle–burden worst direction at least .40, 5-fold ridge) in both
    scans. Otherwise G2 and G3 on that reference are described only.
  - G2, the gap marks failures: the AUC of the score, failures above holders, at least .80: works. Under .70:
    fails. Otherwise unresolved.
  - G3, the gap points at the lost direction. For each failure and view, the worst-gap direction's values (targets
    times u*) are regressed on the seven own parts (standardized; ridge), and the weights' cosine with the code's
    weakest own-part direction (`own_directions`' `weakest_weights`) is taken. A failure points when the cosine's
    size is at least .70 in both views. 5 or more of the 7 point: works. 2 or fewer: fails. Otherwise unresolved.
  - **Verdict.** The proposed term has something to push on, with a given reference, only if G1 passes and G2 and
    G3 both work. If neither R1 nor R2 qualifies, the term goes to section 9 unless the user decides otherwise.
- **Described:** R3 throughout; the linear version; how much of each worst-gap direction the own parts explain
  (ridge) and the seven raw factors explain (boosted, to see curves); the holders' worst gaps.
- **Expectation:** R3 passes G2 and G3: with a complete code as the reference, a lost own part is a lost target
  direction. R1 and R2 pass G1, and G2 may work, but G3 fails for both: their worst gap points at the lesion's
  shift or at curves, as in stages 72 and 80. Moderate confidence.
- **Order and files:** after stage 99's scoring; about 30 minutes on the PC (one export on the GPU).
  `causal/stage101/` (`gap_check.py`, `run.sh`); outputs `gap.json` and `summary.txt`.
- **Ran 1 Dec 16:01–16:08,** before stage 99's scoring rather than after, because the PC was free; the rules are
  unchanged. A smoke test on four codes (after the rules) showed one thing worth recording before the full run.
  Cutting R1 to 64 components drops part of its weak content: all 101 features give last .22 / .34 and
  ventricle–burden worst .38 / .51; 64 components give .08 / .04 and .13 / .09. G1 fails either way (T1 stays under
  .40), so the rule stands as written.
- **Read 1 Dec 16:10, item 80** (`causal/stage101/summary.txt`, `gap.json`). **Neither fixed reference qualifies, so the term
  goes to section 9.**
  - R1, image summaries: **G1 fails** (last .08 / .04, ventricle–burden worst .13 / .09). Described: G2 unresolved
    (AUC .75; every code's worst gap is .41–.60, holders' and failures' alike) and G3 fails (1 of 7). The worst-gap
    direction carries no own-part signal (R² .00–.04). Boosted from the raw factors it reads .20–.58, so it is mostly
    curves and other shared image variation.
  - R2, untrained network: **G1 fails** (last −.06 / −.04). Described: G2 fails (AUC .39, failures below holders). G3
    counts 5 of 7, but on a direction the own parts do not predict out of sample (R² about −.1), from in-sample
    weights, so it is not read as pointing.
  - R3, the control: G1 passes; G2 works (AUC 1.00: failures .42–.63 against holders' .06–.12, with s15 lowest at
    .13 / .10); G3 works (6 of 7; s15 reads .66 / .81). With a complete reference the gap sees the lost direction.
  - **Expectation** (R3 passes; R1 and R2 pass G1 but fail G3): R3 right. G1 wrong for both: the fixed references do
    not hold the weak own parts at all.
  - **Reading.** The gap Codex's term would push on exists only when the reference already holds every factor, which
    on this bank means a complete wide code. With that reference the term becomes "identify wide, then distil
    narrow", which the chart already does (complete non-linearly in 120 of 120 in stage 97). Fixed references fail
    the proposal's own first check (G1). So the term is not built (section 9), unless the user decides otherwise.

