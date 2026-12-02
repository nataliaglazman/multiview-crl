# Completeness is testable without labels (working note, 1 Dec 2026)

Status: a proposition with a short proof, a standard test that implements it, and a simulation check (S3, rules in
`out/burden_feasibility_20261102/HANDOFF.md` section 5, written before it ran). Not yet in the paper draft.

## 1. Why this note

Block identifiability has two halves. "Only": the code depends on the content alone. "All": the code determines all of
the content. Alignment certifies "only" at any width. The "all" half is what fails at the matched width with finite
data, and in the construction (identify wide, chart narrow) it is measured, never guaranteed. This note shows that
"all" can be **tested from the two views alone, without labels**, states what the test needs, and places the
project's label-free tools (the leftover detector ρ1, the cross-seed score q, the rebuild certificate) as instances of
one test.

## 2. Setting

- Content c (shared), styles s₁, s₂ (one per view). Views x_v = f_v(c, s_v), each f_v injective, so c and s_v are
  functions of x_v.
- **Assumption CI:** s₁ ⊥ s₂ | c (the styles share nothing beyond the content). The multiview models of von Kügelgen
  et al. (2021), Daunhawer et al. (2023) and Yao et al. (2024) satisfy it.
- A **code** is any z = g(x₁) computed from view 1. It is **content-only** if z = h(c) almost surely, and **complete**
  if c is almost surely a function of z.

## 3. The result

**Proposition 1.**
(a) If x₁ ⊥ x₂ | z, then z determines c (almost surely). No alignment is needed for this direction.
(b) If z is content-only and determines c, then x₁ ⊥ x₂ | z.
So a content-only code is complete **if and only if** the two views are independent given the code.

*Proof.* (a) By injectivity, c = π₁(x₁) = π₂(x₂) for measurable π_v. Conditional independence of the views then gives
c ⊥ c | z. A variable independent of itself given z has, for every bounded φ, Var(φ(c) | z) = Cov(φ(c), φ(c) | z) = 0,
so its conditional law is a point mass: c is a function of z. (b) If z = h(c) and c = k(z), then z and c generate the
same σ-algebra, and x₁ ⊥ x₂ | c follows from Assumption CI because x_v = f_v(c, s_v). ∎

**Remarks.**
- The test certifies "all", not "only". A code that also carries view 1's style can still pass. The two halves are
  checked separately: "only" by alignment (the views' codes agree), "all" by this test.
- **Views that read content only partly** (each view's reading of a factor is noisy, so c is not a function of x_v):
  x₁ ⊥ x₂ | z then holds exactly when z is *sufficient* for x₂, I(x₁; x₂ | z) = 0, i.e. z keeps everything the views
  share. In the Gaussian reading model of the spectral checks, that means keeping every factor's reading. "Complete"
  then means "keeps all shared information", which is the useful notion on real data such as ADNI.

## 4. The test

Choose feature maps φ₁(x₁) and φ₂(x₂). Under completeness the residuals r_v = φ_v − E[φ_v | z] are uncorrelated across
the views. The **Generalised Covariance Measure** (Shah & Peters, *Ann. Statist.* 2020) tests exactly this:

1. on half the subjects, regress each feature on the code (any regression; they analyse kernel ridge);
2. on the other half, form the residual products r₁ᵢ r₂ⱼ, normalize each, and take the largest in absolute value;
3. calibrate by a Gaussian multiplier bootstrap.

It is asymptotically valid when the product of the two regressions' root-mean-square errors is o(N^{-1/2}), so each
may converge slowly. Shah & Peters also prove that no conditional-independence test is valid against every alternative
when the conditioning variable is continuous. **Some regularity assumption on E[φ_v | z] is unavoidable, and the paper
must state it.**

**Power (heuristic).** Suppose the code misses a content direction w that the two views share with correlation ρ_w,
and the features load on it with standardized weights a₁, a₂. Then the residual correlation is about ρ_w a₁ a₂, and
the max statistic's critical value is about √(2 log(p₁p₂)) / √(N/2). So:

- a weakly shared missing factor needs more subjects, roughly N ∝ log(p₁p₂) / (ρ_w a₁ a₂)². The factor that is hardest
  to learn (the weakest-shared, learned last) is also the hardest to test for;
- features matter twice. They must carry the missing part (large a_v), and they should be few (small p). Wide features
  dominated by style, such as a backbone's 64-unit GAP, dilute the power.

## 5. The project's label-free tools, in this light

- **The leftover detector ρ1** (`pool_check.py`, stage 75). Each view's standardized backbone GAP, minus a kernel ridge
  map from that view's code (out of fold), then the top held-out canonical correlation between the two views'
  leftovers. This is a residual conditional-dependence statistic with φ_v = GAP: a GCM-type test, with CCA in place of
  the max over pairs. It separated holders from failures at 8 units (AUC 1.00, stage 76 B) but not at 9–10 units
  (item 60). Section 4's reading: there the missing part may load weakly on the GAP, or be diluted by its 64 units.
  This is to check.
- **The cross-seed score q** (`panel_check.py`, stage 84 A). Code A predicts the other view's shared variates of run
  B's code. This is a sufficiency check of A against the content B holds, with φ₂ = B's code: few features, and
  content only. It has power exactly when some other run holds what A lacks, which is why the top score is complete
  in every triple that contains a complete code.
- **The rebuild certificate** (stage 84 B; the draft's Proposition "chart"). A chart z′ = ψ(z) is complete if z is
  complete and ψ is injective on z's image. The certificate bounds the second; this test supplies the first. Together
  they give the whole construction a label-free check: train wide (any loss), **test** that the wide code is
  complete, chart narrow, **certify** the chart.

## 6. Checks

- **S3** (simulation; rules in HANDOFF section 5): size, power at the simulation's weak factor, and the scaling of the
  smallest detectable ρ_w with N and p, on codes built to be complete or to trade factor 4 for a curve.
- Next, if S3 holds: re-read stages 76 and 84's detectors as GCM tests, with valid p-values in place of rankings, and
  test the bank's codes with φ = other runs' codes (low p, content only) against φ = GAP.

## 7. Related work (searched 1 Dec 2026; recheck before writing)

- Federici et al. (ICLR 2020), multi-view information bottleneck: sufficiency for labels, and the multi-view redundancy
  assumption, used as a training objective rather than a test.
- Shah & Peters (Ann. Statist. 2020): the GCM test and the hardness of conditional-independence testing.
- Duan et al. (ICLR 2020), UDR: unsupervised model selection by agreement across seeds, for disentanglement.
- Garrido et al. (ICML 2023), RankMe: label-free quality by effective rank (collapse), not completeness of shared
  content.
- Joshi et al. (UAI 2026), "Who guards the guardians?": evaluating identifiability with ground-truth metrics is fragile.
- Rusak et al. (AISTATS 2025), AnInfoNCE: a loss for anisotropic views, without a check that its assumptions hold.

No published label-free test of block identifiability's "all" half turned up in this search.
