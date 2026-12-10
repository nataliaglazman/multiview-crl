# Burden feasibility: the dated log (section 1 of HANDOFF.md until 10 Dec 2026)

Moved verbatim from section 1 of `HANDOFF.md` on 10 Dec 2026 (lines 22–164 and 182–910 of
`HANDOFF_archive_20261210.md`).
Entries are in the order they stood, which is not strictly by date. New entries go at the end.

- **30 Nov, 18:35:** stage 86b read (section 6, item 74): still creeping, as expected. At 180,000 steps (nine times
  the recipe) seed 4 still fails. Its last value is .19 / .16, up from .09 / .10 at 120,000 and under half the .40
  it needs. Stages 85, 86 and 87 are read (section 6, items 71–73).
- **30 Nov, about 10:15:** stage 90's rules are written (the label-free width on ADNI, section 6). Part A runs on the
  PC; B and C wait for the user's OK to use the cluster.
- **30 Nov, about 10:50:** stage 91's rules are written (where the quarter bank's section is lost; no training;
  section 6). It runs on the PC after stage 90's part A.
- **30 Nov, 12:49:** stage 90 C (three ADNI code-batch seeds at 20 units) submitted as `burden-s90-c`.
- **30 Nov, about 13:00:** stage 92's rules are written. It covers the quarter bank at 11 units (two Run:ai jobs) and
  the backbone's shared part charted (PC, no training); section 6.
- **30 Nov, 16:44:** stage 90 C finished. Its pick reads 13 units, four below the first guess of 17. So the rules call
  for C's one repeat at 16 units (C2, planned in section 6). It was submitted at 16:57 as `burden-s90-c2`, with the
  user's OK.
- **30 Nov, 19:57:** stage 90 C2 finished; rule 1 fails (section 6). The 16-unit pick reads 10, against 13 at 20 units
  and 14–17 at 24. On ADNI the label-free width follows the trained width; there is no stable |C| at 16–24 units.
- **1 Dec, 10:03:** stage 90 C3 submitted as `burden-s90-c3`: three ADNI code-batch seeds at 32 units (rule E,
  written before, in section 6). It asks whether the reading levels off (11–15 works) or keeps climbing (19 or more
  fails). It is scored on the cluster and needs nothing on the PC. Expected done about 14:00–15:00.
- **1 Dec, 11:10:** stage 100 submitted as `burden-s100-a` and `-b`: AnInfoNCE at 8 units, seeds 6–15, with rule G
  written before (section 6). Training should end about 14:15; scoring follows stage 99's on the PC.
- **1 Dec, 14:26:** stage 100's early read settles rule G: **it fails.** AnInfoNCE holds 0 of the first 6 finished
  seeds (the cosine reference holds 3 of the same 6), so it can reach at most 4 of 10. A learned per-unit metric does
  not complete the matched-width code (section 6).
- **1 Dec, 15:44:** stage 90 C3 read: **rule E fails, the ADNI reading keeps climbing.** At 32 units the pick reads
  23 (the other seeds 19 and 20), against 10 at 16 units and 13 at 20. Every direction is still shared on unseen
  subjects. Not final until stage 99's control (section 6, stage 90).
- **1 Dec, 15:20:** stage 100 read in full: AnInfoNCE holds **1 of 10**, the cosine reference 5 of 10 at the same
  seeds. Read non-linearly, AnInfoNCE's codes reach .40 in 7 of 10 (the reference's 6). It keeps the content in a form
  the linear rule cannot read.
- **1 Dec, 16:10:** stage 101 read (rules written 16:00, section 6): **Codex's proposed term has nothing to push on
  at matched width.** Its worst-direction prediction gap, against fixed references (image summaries, an untrained
  network), neither marks the failing 8-unit codes nor points at what they lost. Neither reference holds the weak own
  parts itself. Against a complete 10-unit code the gap marks all 7 failures and points at the lost direction in 6,
  but that reference needs the wide code first, which is the method. Stage 102's rules (the codes on independent
  factors) are written too; it runs after stage 99's scoring.
- **1 Dec, 19:55:** stage 99 read (item 79; section 6): **training too wide costs the causal estimates nothing, and
  charting down costs more the wider the parent.** All 15 codes at 16, 24 and 32 units are complete. The 24- and
  32-unit codes' rbf bias is .079 / .074, against the 10-unit codes' .080 / .073 (V1 fails), and their 8-unit charts'
  is .121 / .109 (V2 fails; V3 unresolved, .029 above the 10-unit codes' charts). The case for the chart rests on
  completeness and linear readability; chart from a parent slightly wider than |C|.
- **1 Dec, 20:05:** stage 102 read (item 81; section 6): **completeness carries over to independent factors; frozen
  readouts do not.** On `bank_nofield_fixedpos`, every complete code and chart from the main bank still holds all
  seven factors (K1–K3 work: 8 of 8 holders, 10 of 10 10-unit codes, 10 of 10 7-unit charts read non-linearly).
  Readouts fitted on the main bank lose .1–.2 R² on the factors with causes and nothing on brain and lr (K4 fails,
  median worst drop .22), so readouts must be refitted when the correlations change.
- **2 Dec, 07:15:** stage 106 A0 read (section 6): **counting the directions both views share cannot find the width
  even where it is known.** On the main bank (|C| = 7), directions agreeing above .8 number 13–16 at 16 units and
  16–20 at 32, with no step at 7. ADNI's stage 90 counts look the same.
- **2 Dec, about 08:00:** stage 106's ADNI parts read (item 82; section 6): **ADNI's shared content is not the
  scanner.** Removing site, protocol and phase leaves the agreement curve unchanged (A2 fails), no shared direction
  is more than 8% scanner, and the codes read site at only two to three times chance (B1 unresolved). The curve is a
  continuum (A1), and its strongest directions survive a year between scans. No width follows from it.
- **2 Dec, about 10:05:** stage 107's banks read (item 84; section 6): **TwoNN on the two views' averaged code reads
  the true width at every code width; the cross-view bottleneck and local PCA follow the code's width.** TwoNN medians
  are 6.6–7.4 on the main bank (|C| = 7; codes 8 to 32 units) and 9.2 on the drawn bank (|C| = 10).
- **2 Dec, about 10:10:** stage 107 R3 read (item 84): **on ADNI, TwoNN reads about 8–11 and rises modestly with the
  code's width.** Medians 8.3 / 10.0 / 9.8 / 11.1 at 16 / 20 / 24 / 32 units: unresolved by the rule (span 2.8). Noise
  does not inflate it. It agrees with stage 105's anchor width at 16–20 units and is half the label-free reading at 32
  units. It ran on the cluster's login node with a standard-library script (the user's choice). Corrected about 11:20
  after stage 108: "about 10" stands (true widths 7.6–10.8), but the rise may be partly the code's width itself, so
  whether ADNI's width levels off is open; 48- and 64-unit codes would test it.
- **2 Dec, about 11:05:** stage 108 read (item 85; section 6): **TwoNN can see a rise in width at ADNI's sample size,
  and its ADNI readings correspond to a true width of about 11 at 32 units (9.6–13.2).** In bank-like synthetic codes
  a true rise from 12 to 16 moves it by 2.1–4.8, but the code's width alone adds up to 1.1 at D = 12 and 2.2 at D = 16.
  Both rules are unresolved, so wider ADNI codes are the user's call. ADNI's rise on subsets matches folding, not a soft
  edge.
- **2 Dec, 11:19:** stage 109 submitted as `burden-s109-c48` and `-c64` (48- and 64-unit ADNI codes, three seeds
  each; rule W written before, section 6). Both were running by 11:30. `wait_s109.sh` copies back the aggregates
  only; read with `adni_twonn.py read` (section 6).
- **2 Dec, 12:37:** stage 110 submitted as `burden-s110-a` and `-b` (plain InfoNCE at 8 units, seeds 6–15; rule P
  written before, section 6). It is the outline's matched-width baseline, the only new training before 22 Jan.
  `causal/stage110/wait.sh` copies the runs back and starts `score.sh` on the PC; expect the read about 16:00–16:30.
- **2 Dec, 13:58:** stage 103 read (item 86; section 6). The paper-outline session scored it at the user's request,
  with the owning session's agreement. **Seed 4 plateaus and does not repair.**
  - At 400,000 steps (twenty times the recipe) its last value is .22 / .22, against .20 / .22 at 200,000
    (+.0013 / +.0004 per 10,000 steps). It fails at all four scored checkpoints.
  - The creep seen since 130,000 has stopped. The expectation (still creeping, .28–.38) was wrong.
- **2 Dec, about 15:10:** stage 109 read (item 87; section 6). **Rule W keeps growing: ADNI's TwoNN does not level
  off by 64 units.**
  - Medians: 13.75 at 48 units and 14.65 at 64, against 11.08 at 32; the series from 16 units is 8.3 / 10.0 / 9.8 /
    11.1 / 13.8 / 14.7.
  - Stage 108's calibration (post hoc) puts the 64-unit codes at a true width of about 14, against about 11 for the
    32-unit codes, so the rise is not the code's width alone.
  - Subsets do not fall, and the noise ratio stays small (.033–.048).
  - For the paper, ADNI's width is a stated tolerance checked against the FreeSurfer anchors (8–12 units, stage 105),
    with this series as the sensitivity analysis.
- **2 Dec, 16:01:** check S12 started (section 5, rules written about 15:58, before its code ran; the user
  asked: "can we at least test it?"). It runs S11's simulator with the crops this bank's renderer allows (ventricle,
  lesion, temporal, cortex) to see whether region-crop views would hold the own parts before any image code is
  built. CPU only, `nice -n 10`, 6 jobs × 2 threads; restarted 16:53 with thread caps (see section 5). **Read
  17:50: the crops make the code complete (6 of 6) but never linearly readable (0 of 6). Region crops on images are
  not proposed.** Log `spectral/s12_run.log`, report
  `spectral/s12_report.txt`.
- **2 Dec, 16:16:** stage 112 submitted as `burden-s112` (section 6; rules written about 16:10; the user chose
  Run:ai). It is the ADNI causal benchmark, the plan's E8d, with no training. A simulated treatment and outcome,
  confounded through stage 105's FreeSurfer anchors and ADNIMERGE's age, sex, education and APOE4, are estimated
  with each adjustment set: the picks' codes, twins and charts. Read with `causal/stage112/fetch_s112.sh`.
  - **The first run was a design failure** (my bug: the anchors were not standardized; and ADNIMERGE lacked 723
    subjects).
  - **112b (the fix; the user's OK) read about 18:10:** E1 works, E2 unresolved (11 of 20), E3 fails.
    - On 226 held-out subjects the codes remove .38–.63 of general anatomical confounding (their twins −.12 to .11).
    - They remove .77–1.05 of what is specific to the ventricles, but little that is specific to brain, the
      hippocampus or thickness.
    - The image's 64 principal components do as well.
    - The charts keep their parents' estimates on all 826 subjects but not, by the letter, on the noisy held-out
      ones.
- **2 Dec, 16:38:** stage 113 submitted as `burden-s113-c96` and `-c128` (96- and 128-unit ADNI codes, three seeds
  each, with a TwoNN calibration at those widths; rule V written before, section 6; the user asked: "i think we should
  try a wider run to see if adni levels off"). **Read about 22:15: rule V levels off, at the edge.**
  - Calibrated widths 11.1 / 14.2 / 15.1 / 15.7 at 32 / 64 / 96 / 128 units: each 32 units adds less (+3.1, +0.9,
    +0.5). From 64 to 128 units the rise is +1.41; the rule's limit is 1.5, and "keeps growing" needed 3.
  - By seed (post hoc) the 64 → 128 rise is +0.5, +1.6 and +1.8, so two seeds sit just past the limit.
  - Raw TwoNN medians are 15.82 at 96 units and 16.63 at 128 (14.65 at 64). Up to 1.37 of such a rise is the wider
    code itself.
  - For the paper: the width series behind the stated tolerance slows to about 15–16 (calibrated) by 128 units. It
    has not been shown to stop.
- **2 Dec, 20:03:** stage 111 scored (section 6). **Rule L: check S10's Euclidean loss does not help at matched width,
  in either arm.** With the recipe it holds 3 of 10, against 5 of 10 at the same seeds (read non-linearly 7 against
  6); with plain batches 0 of 10, as stage 110's plain InfoNCE (0 of 10, its `summary.txt`). The sphere is not what
  costs the matched-width code.
- **3 Dec, 10:16:** stage 114 submitted as `burden-s114-c256` (256-unit ADNI codes, three seeds, with the
  calibration extended to 256 units; rule X written before, section 6; the user asked: "let's try one with a bigger
  size"). It levels off if the calibrated width stays within 1.5 of 128 units' 15.65, and keeps growing if it is 3 or
  more above. Expect the read in about 3–6 hours; `wait_s114.sh` writes `causal/stage114/summary.txt`.
- **3 Dec, 10:27:** check S13 started (section 5, rules written about 10:26, before its code ran; the user asked:
  "also can we try to run it at the correct dense vector size?"). S12's crops with one 7-unit code, one unit per
  factor, where the temporal and cortex crops share one global block, against two whole views at 7 units. CPU only,
  `nice -n 10`, about 45 minutes. Report `spectral/s13_report.txt`. **Read 11:20: the crops at 7 units are
  complete (6 of 6, against 0 of 6 for two whole views at 7) but never linearly readable (weakest direction
  .03–.04). With crops beside the whole views, the whole view's code is complete in 0 of 6. Region crops stay
  dropped.**
- **3 Dec, 11:22:** stage 115 submitted as `burden-s115` (section 6; CPU only). It runs causal discovery with
  causal-learn's PC on the method's charts (11 and 14 units), with age, sex, education, APOE4, the four plasma
  markers and MMSE, plain and with background knowledge (no edges into age, sex or APOE4).
  - The first submission failed at the twin chart. The twins share too few directions to chart at 11 units.
  - At the user's choice, each twin enters as its top shared directions at the same width. Resubmitted at 11:27.
  - `wait_s115.sh` copies back the aggregates.
  - **Read about 11:50 (resubmitted 11:40 as `burden-s115b`; 570 subjects): B1 unresolved in both versions**
    (Δ +0.60, +0.17, +1.08, +0.69).
    - The method's charts link NfL (.50–.74 against .10–.32) and GFAP (.15–.48 against .06–.14) to anatomy far more
      often than their twins, and MMSE slightly more often.
    - Neither links p-tau217 or Aβ42/40 directly.
    - The background knowledge changes only the direction at age and sex, which the plain run pointed the wrong way.
- **3 Dec, about 15:20: stage 114 read. Rule X levels off,** but slowly. The calibrated width is 16.78 at 256 units
  against 15.65 at 128 (+1.13). The rise per doubling goes 3.10, 1.41, 1.13, and all three seeds rise about 2.5 from
  64 to 256. ADNI's calibrated width is about 16–17 at 256 units and still gaining about 1 per doubling.
  - **Corrected about 15:50** (described, post hoc; Codex's code audit, item 3). The calibration's view noise
    (.025 at most) was below ADNI's own (.06–.07). At ADNI's measured noise the calibrated widths are about 2 lower:
    13.54 at 128 units and 14.24 at 256 (+0.69). Rule X still levels off. So quote about 14 at 256 units at ADNI's
    noise, or 16–17 at the calibration's (section 6, stage 114).
- **3 Dec, about 15:20: stage 115b read.**
  - **The kernel test (primary) fails B2** (Δ −0.06 to +0.22). The image block links to age, sex and MMSE for
    codes and twins alike, and never to NfL, p-tau217 or Aβ42/40.
  - **The linear block test is unresolved** (Δ +0.58 to +1.32), with stage 115's NfL and GFAP pattern.
  - So the code's extra biomarker links depend on a linear test and do not survive the kernel test.
- **3 Dec, about 15:40: check S14 and the autoencoder comparison settle it: the NfL link is not claimed.**
  - S14 (section 5; synthetic, ADNI-shaped): the kernel test is not underpowered. It finds real image–NfL links as
    often as the linear test.
  - But with no link and NfL and the image both depending on age non-linearly, the linear test reports one in 30% of
    draws, and the kernel test in none. Verdict: spurious only.
  - The other session's autoencoder comparison (read in its block): a reconstruction autoencoder, and even an
    untrained one, links NfL by the linear test (.42–1.00).
  - So ADNI's linear NfL link most likely reflects non-linear age, not anatomy the method found.
- **3 Dec, about 15:40: stage 116 started** (section 6). It reads the harder banks' existing codes non-linearly,
  since a search of both handoffs (corrected in the 11:25 entry) found they were only ever read linearly.
- **3 Dec, 15:46: stage 116 read, and the completeness table (the user's step 2).** Complete means both kernel-ridge
  values (own parts' last value, ventricle–burden worst direction) are at least .40 in both views (stage 96's rule).
  In the simulations it means every own part is at least .7 of the ceiling.

  | bank | representation | complete, non-linear | linear holds | source |
  |---|---|---|---|---|
  | main | trained 10u, code batches | 15 of 15 | 15 of 15 | 116 |
  | main | trained 10u, no code batches | 0 of 5 | 0 of 5 | 116 |
  | main | 7u charts at \|C\| of 10u parents | 9 of 9; 10 of 10 | 7 of 9; 6 of 10 | 96 A1; 97 F4 |
  | main | 8u charts at \|C\| + 1 | 14 of 14 (main and quarter) | 14 of 14 | 96 |
  | main | trained 8u (matched width): holders; failures | 8 of 8; 1 of 7 | 8 of 8; 0 of 7 | 96 A2 |
  | main | trained 16–32u | all 15 | all 15 | 99 |
  | quarter | trained 8u | 0 of 5 | 0 of 5 | 116 |
  | quarter | trained 10u | **8 of 10** | 4 of 10 | 116 |
  | quarter | trained 11u | 7 of 10 | 5 of 10 | 116 |
  | quarter | 8u charts at \|C\| of 10–11u parents | 9 of 9 | 1 of 9 | 96 A1 |
  | quarter | 6u charts (below \|C\|, control) | 0 of 4 | 0 of 4 | 96 A3 |
  | drawn | trained 13u | **0 of 10** | 0 of 10 | 116 |
  | drawn | trained 12, 14, 16u | 0 of 3 each | 0 of 3 each | 116 (stage 79's codes) |
  | main | trained 8u, the recipe (matched width) | 6 of 10 | 5 of 10 | 116 (10 of the 15 codes in 96 A2; all 15: 9 of 15) |
  | main | trained 8u, AnInfoNCE; Euclidean E | 7 of 10; 7 of 10 | 1 of 10; 3 of 10 | 116 (stages 100, 111) |
  | main | trained 8u, plain batches: plain InfoNCE; Euclidean EP | 0 of 10; 0 of 10 | 0 of 10; 0 of 10 | 116 (stages 110, 111) |
  | independent | 7u charts | 10 of 10 | 6 of 10 | 102 K3 |
  | simulation | overlap or crop views (S10–S13) | 6 of 6 in every overlap or crop arm | 0–6 of 6 | S10–S13 |
  | simulation | whole views at the same width (S11–S13) | 0–3 of 6 | 0 of 6 | S11–S13 |

  - **Reading:**
    - Read non-linearly, the method is consistently complete on the main bank. Its charts at |C| and |C| + 1 are
      complete on the quarter bank too (9 of 9, 14 of 14).
    - The quarter bank's trained 10–11u codes are mostly complete (15 of 20).
    - It fails where the lesion's exact position is shared (drawn bank, 0 of 19 at 12–16u) and without code batches
      (0 of 5 at 10u; 0 of 10 at 8u, twice).
    - **Matched width is not consistent even non-linearly:** the recipe at 8 units is 6 of 10, and the best loss
      variants 7 of 10. So the method's train-wide-then-chart step is what makes completeness consistent: charts at
      |C| are 19 of 19 and wide codes 15 of 15.
  - ADNI has no factors, so no completeness count.
- **3 Dec, 15:40–15:46: the user's step 1 also covered GFAP and amyloid/tau,** asked "what about GFAP? and
  amyloid/tau?".
  - GFAP: the code links it more than the twin in every analysis (kernel .02–.10 against .00; linear .12–.50 against
    .00), and unlike NfL the autoencoder does not. But GFAP rises with age, and S14 simulated the age artefact only
    for NfL.
  - Proposed, not run: the linear block test on ADNI with age entered non-linearly (a spline), and a marginal
    image–p-tau217 test. A small cluster CPU job, waiting for the user's go-ahead.
  - p-tau217 and Aβ42/40 never link to the image in any block-level graph, for either test, code, twin or
    autoencoder. They link through APOE4 and MMSE.
- **3 Dec, about 23:00: stage 117 read (section 6), the GFAP and amyloid/tau question on ADNI.** Its replica
  reproduces 115b exactly.
  - **NfL survives age entered non-linearly** (rule A1: the code keeps .83 of its lead over the twin; an artefact was
    expected). So S14's age artefact does not explain the linear NfL link; why the kernel graph drops NfL is open.
  - **GFAP mostly does not** (keeps .28, "partly", just above the .25 artefact line), and never links in held-out
    subjects.
  - **p-tau217 relates to the code beyond age and sex** (rule B1: kernel p ≤ 1e-3 in 4 of 4). The twin's relation
    runs through age (marginal 4 of 4, given age and sex 0 of 4). NfL and GFAP behave the same for the code (4 of 4
    each), MMSE for both, Aβ42/40 for neither.
  - Held out (163): the linear test still sees p-tau217 and NfL beyond age and sex for the code (3 of 4 each; twin
    0); the kernel test does not (p .02–.2).
  - PC still keeps p-tau217 off the image. These are associations adjusted for age and sex only, not effects.
- **4 Dec, about 00:10: stage 117b read (section 6), the consensus graph and FCI, at the user's request.**
  - The consensus image node for the trained code is age, sex and MMSE; no plasma marker. The twin's is sex and
    MMSE, with age unstable.
  - FCI keeps PC's adjacencies and nearly all its arrows, because the background knowledge orients edges out of age,
    sex and APOE4 and FCI's rules carry that downstream. It reads image–MMSE as a hidden common cause (↔), never as
    image → MMSE, and education o→ MMSE.
  - Check S15 (section 5) found the kernel test calibrated, at the user's question.
  - Artifact version 4 has the consensus view.
  - Next, at the user's request: the same analysis on the wide codes (stage 118: 64 and 256 units, three seeds, the
    top 14 shared directions, twins built first).
- **6 Dec, 02:38: stage 131 read (section 6; recorded about 20:25). Training at 2 mm: rule T unresolved, rule K
  keeps.** Stage 90 C's 20-unit recipe on `adni/bank_n4_96`, three seeds, against the same seeds at 3 mm (an exact
  replica of stage 105). Thickness Δ +.015 | +.010, hippocampus −.012 | −.054 (FLAIR lower in every seed): no gain
  on the fine anatomy. WMH rises +.06 | +.08 (apart above in both views), the only anchor that gains.
- **4 Dec, 17:04: stage 130 read (section 6). No gain at 2 mm.** A 2 mm ADNI bank (`adni/bank_n4_96`, the same
  subjects) reads thickness .15–.19 and the hippocampus .45–.46 from every voxel, the same as 3 mm (differences
  within ±.02). Training at 2 mm is not proposed; resolution is not what limits thickness.
- **4 Dec, 16:41: stage 123 read (section 6). The contrastive code wins on every rule** (the recipe's encoder, the
  same widths and seeds, the synthetic main bank).
  - I: complete codes, reconstruction 0 of 10 at both widths, against 6 (8 units) and 10 (10 units).
  - S: the median own-style excess is .84 for reconstruction against .01–.02.
  - E: effect bias is .19–.21 for reconstruction against .07–.09, about +.10 to +.13.
  - Discovery F1 is .59–.62 against .92–.95.
- **4 Dec, 15:38: stage 128 read (section 6). A design failure.** Task P (treatment also driven by the T1 protocol)
  failed its calibration: adjusting for the protocol explicitly gives 0.95 times W's bias, not ≥ 1.10. So rule P is
  unreadable. The described differences point the predicted way (Δ +.16 / +.07) but sit within the held-out noise.
  At this sample size the protocol's cost is not measurable.
- **4 Dec, 15:23: stage 125 read (section 6).** Acquisition nuisance in ADNI's codes; an exact replica of stage 106's
  audit. **N and S are unresolved by the letter.** But the reconstruction codes read the acquisition protocol (T1
  protocol family: margin .22 / .20) where the method's chart barely does (.03 / .03), and untrained they read almost
  none. Each scan's own intensity statistics carry anatomy on real scans, so the style measure does not isolate style.
  The theory's nuisance difference exists on ADNI, as protocol; stage 122's treatment ignored it.
- **4 Dec, 11:51: stage 122 read (section 6).** Stage 112b's confounding benchmark, an exact replica, with the
  autoencoders added. **A is unresolved (G: chart .25 / .49 against the 64³ autoencoder's .47 / .44); B fails (2 of
  10).** On all 826 subjects every trained code, contrastive or reconstruction, removes about the same (G .33–.37),
  and the image's PCA scores as much or more. The benchmark does not separate the objectives.
- **4 Dec, 10:44: stage 120 read (section 6).** A full-resolution (64³) autoencoder baseline, converged by early
  stopping, in stage 115b's biomarker graph. **C holds; M unresolved; L stands.**
  - M: MMSE under the kernel test, d = −.36 / .82. In T1 the autoencoder links MMSE more often than the chart; in
    FLAIR less, but there the chart's untrained control matches the chart.
  - L: the autoencoder links NfL under the linear test .64 / 1.00, the chart .18 / .02.
  - The biomarker links remain no evidence for the method.
- **7 Dec, about 22:40: stage 155's rules written (section 6): stage 149's read map on the method's charts.** A
  desktop session explained the region stages to the user and traced stage 149's misses in M10 (brain, burden) to
  the 10-unit codes' spare directions, which crops also read; the ceiling's noise-filled spare units never tested
  this. Its pre-rule check: M10's directions are partly functions of each other (unique share median .31–.61),
  stage 97's 7-unit charts' are not (.83–.86). The user said "Yes, draft rules". Rules H7 and H8 ask whether the 7-
  and 8-unit charts of the same codes carry the four pieces (8 of 10 each). No training; on the PC after S16.
  **Built 7 Dec about 22:53** (the user said "Yes, build it"): `causal/stage155/chart_map.py`, its toy test (14 of
  14 pass) and `run.sh`, started 22:53 (PID 3434987, log `causal/stage155/run.log`). It waits until S16's grid and
  every other heavy report have ended and the load is under 8, then runs the test, parity, the 20 charts with the
  curve ceiling, the unique shares and `summary.txt` (about an hour).
  **Read 8 Dec about 01:30: H7 2 of 4, "it does not"; H8 2 of 4, "it does not".** By the fixed reading, the
  spare directions are not enough, and the region line waits until after 22 Jan. Described: the spare directions
  explain brain's miss and the extra crop ranks, but not burden's. The 7-unit charts' ranks are step A's own
  (V 2, L 3, T 5, C 4), and brain rises from 1 to 7 of 10. The curve ceiling (d) reproduces M10's ranks and its
  brain miss. Burden falls from 7 to 5 (8-unit charts: 1). Details in section 6.
- **8 Dec, 20:05: stage 165 read (section 6). Rule R165: unresolved. On ADNI, moving the crops onto each person's
  anatomy does not lift the readout, and neither do more components.**
  - Median gain over the current crops: M1 (moved by the segmentation) −.01; M2 (template match) +.03; 256
    components −.08.
  - The segmentation's own volumes read the ventricles at .90 and deep grey at .70, where the crops read .64 and .34.
    So the image carries that anatomy, and the fixed-voxel readout misses it. Rigid misalignment is not the reason.
  - Stage 166's A166 would test a learned readout in its place.
- **8 Dec, 19:24: stage 165 submitted as `burden-s165` (CPU), after its revised synthetic check passed (section 6).**
  Moving each crop by the true shift wins back all of the .19 that a 2-voxel shift costs. The label-free template
  match wins back .18, so M2 is in the ADNI rule. The segmentations (2,592 files) are now on the cluster, verified
  against the PC's.
- **10 Dec, 05:31: stage 167 read (section 6): neither arm passes (0 of 5 each; A holds 38–43 of 57, B 36–39), and
  the two arms trade lr for sulcal.** Whole-code batches (A) keep sulcal in 14–15 of 15 parcels and lr in 3–4;
  per-parcel batches (B) keep lr in all 15 and sulcal in 0–1. Either arm's held entries together reach 51–56, but
  g09–burden is held in neither (reads ≤ .10 against u .56), so no run passes. The blocks stay about 4 dimensions
  wide. A is the reference arm for stages 169–171; nothing is submitted without the user's choice.
- **10 Dec, 09:19: stage 172 submitted (section 6): arm B trained to 80,000 steps (B80), and the same with stage
  169's dense readout (D80), seeds 166–170, 10 A100 jobs.** It asks whether B's lr-for-sulcal trade is a race
  (R172), whether either arm passes (L172), whether the dense readout gives g09 its burden (G172), and what the
  dense readout adds or costs (D172). At 09:20, four B80 runs were training and six jobs were queued. A B80 run takes
  about 10 h and a D80 run about 9 h, so the read is expected late on 10 Dec or on 11 Dec; `wait.sh` scores it
  automatically. B80 replaces A as the reference arm for stages 170–171; stage 169 is not run as written.
- **9 Dec, 16:16: stage 167's reading fixed before its results (section 6): the per-block rule stands.** lr and brain
  must be held by each block whose parcel shows them (15 and 13 parcels), not only by all blocks together; the joint
  read is described. The user said "Ok". At 16:07 the runs were 0 of 10 done, 8 running, 2 queued, no errors (seed
  166: A at step 28,400, B at 31,100 of 40,000); the full read is expected late tonight or early on 10 Dec.
- **9 Dec, 12:03: stage 168 read (section 6): stage 166's parcel training was far from finished, and nothing is
  missing from its code.** The loss fell faster at the end than the start. Sulcal, ventricle and burden reads were
  still climbing; lr and brain were flat. All 57 entries are in the whole code, and the blocks are 97% factor content.
  But each block is about 3.5 dimensions wide, and the global factors sit spread over blocks (lr: .97 from all its
  blocks together, .36 from one). Whole-code batches hold lr nearly constant within a batch (spread .39 against .86),
  so no block gains by encoding it. Against a matched-width bar (8 components) the blocks hold 28–32 entries, not
  16–21. g09 learns slowest: it has the fewest shared directions (34 against 44–46), and a fifth of the lesion lies in
  it. Two of my earlier explanations were withdrawn: jitter hiding lr, and the lesion being a rare spill into g09.
- **9 Dec, 11:15: stage 167 submitted (section 6; rules written 10:40): stage 166's GEO16 parcel training, twice as
  long (arm A) and with each parcel's batch drawn from its own block's neighbourhoods (arm B), seeds 166–170.**
  Ten A100 jobs, `burden-s167-{a,b}-sSEED`, about 5–6 h each. The user said "Yes" to the rules and the batch change,
  and "Can you run it for me" to the submission. Parity with stage 166's trainer passes; arm B holds the training
  images on the GPU (identical values), 0.65 s/step on the 3090 against A's 0.74. `wait.sh` copies the runs back,
  exports, scores and writes `causal/stage167/rules.txt`.
- **9 Dec, 10:12: stage 166 synthetic scored (section 6). S166: does not; T166: tolerates; A166 not run.**
  - S166: no run passes. Blocks hold 16–21 of 57 (parcel, factor) entries. g09's burden is never read (≈ .02 against
    .56); g10's burden always holds.
  - T166: the blocks lose .11 under the 2-voxel shift against the components' .29. Their level is .32 against .49,
    so the guard passes. They read least the factors the components lose most, so part of the gap may be less to lose.
  - The 128-unit code is complete as a whole; each 8-unit block is pure but only about 3.5 dimensions wide.
- **8 Dec, 23:35: stage 166 built on the PC (section 6); nothing submitted.** `causal/stage166/parcel_warm.py`
  is stage 145's crop trainer, taking any list of parcel masks. 13 tests pass. The parity check passes: stage 145's
  four crops at seed 81 give identical losses and records over 200 deterministic steps. GEO16 smoke: 0.74 s/step
  and 14 GB on the 3090. The exports and the `--real` path work. Next: job scripts for the 5 synthetic seeds, then
  the user's OK to submit.
- **8 Dec, 19:10: stage 166's rules written (section 6): contrastive training on GEO16's parcels.** No contrastive
  model has been trained on the geometric parcels. Stage 145 trained four hand-drawn synthetic crops and failed
  because the small ones gave the loss too little; GEO16's parcels are all large. The plan:
  - stage 145's crop trainer with the 16 parcels, 8 units each;
  - synthetic first: S166 asks whether each block holds what its parcel shows, and T166 whether it tolerates the
    shift that costs fixed-voxel components .19 (stage 165);
  - then ADNI: A166 asks whether the blocks read the measure groups better than the parcels' components.
  Not built. The Run:ai jobs need the user's OK.
- **8 Dec, 18:26: stage 158 on ADNI: with only the ageing score removed, the anatomical crops separate 4 pieces
  (rule A158 passes): global size with deep grey in all seven, ventricles in V, PV, DG and CB, medial temporal in MT
  and LT, asymmetry in V and PV. The gate fails (the read map recovers no piece even at its ceilings), so no code is read with these pieces; GEO8 does not
  separate (section 6).**
- **8 Dec, 18:21: stage 161 (label-free crop-pair sharing, ADNI) finds subset-shared structure; stage 160 (learned
  sharing) fails on synthetic; stage 158 still running (section 6); read at 18:26, see the next entry.** Without labels, V, PV and DG share a block
  (6–9 dimensions, reading the ventricles) that CB does not share, and MT shares 2 dimensions with every crop that
  FreeSurfer barely names. Stage 160's gates never switched off, so A160 is not run. Stage 158's watcher stopped at
  16:06 (no file changed for 90 minutes while the job worked); the job is still running and the watcher was
  restarted with a 300-minute limit.
- **8 Dec, about 15:30: the longitudinal proposal brought up to date (`LONGITUDINAL_PROPOSAL.md`; no stage claimed,
  no code read).** The user asked a desktop session to continue the 7 Dec plan (one person's close and far visits,
  reframed as population tests against known-answer references).
  - Step 0, synthetic, now has a concrete design and draft rules L0–L3. Visit 2 is rendered for the main bank's 1,000
    test subjects in three arms: a re-scan, each factor's own part moved, and the move passed down the SCM.
  - L2 asks whether a code with a silent loss of factor k (raw value read, own part lost) misses k's change.
  - A pipeline probe settled the renderer question. `render_pseudo_mri` replays stored subjects to within one float16
    step, at 0.1 s each, with no patch needed.
  - Steps 1–2 (ADNI's other visits) now default to 2 mm. Each needs a small code option, listed in the proposal.
  - The brain masks' source (`ADNI_stripped_masks`) is unknown; nothing on the PC writes that name.
  - Waiting on the user for three things: rules for step 0, the LONI image list, and the mask tool.
- **8 Dec, about 21:25: stage 164's synthetic control fails (section 6); nothing submitted, the user's choice is
  needed.** The scanner and age cases pass (rule N reads "scanner" in 8 of 10 draws, "age" in 9 of 10), and no set
  ever explains away a real link (0 of 10). But a real link of ADNI's size is found by stage 159's pipeline in 7 of
  10 (8 needed), every set reaches "does not explain" in 2 of 10, and rule N reads "neither" in 4 of 10, so judging
  by rule N (19:20's option (b)) fails too. Correction to the 19:20 entry: its calibration ran on the toy's earlier
  settings (20 sites), not on the control's draws. Stronger real links (no shuffles): .26 (partial R² .073) is found
  in 9 of 10 with "neither" in 7; .30 (.088) in 9 and 8. Adding a set's columns moves the ratio by chance about as
  far as rule E's .75 line. New options (a)–(c) in section 6; (b) recommended.
- **8 Dec, about 19:20: stage 164 built; its synthetic control runs (section 6).** One amendment before any ADNI result: the base takes each set's columns in full (with only its top 10 components, a planted scanner link survived). Calibration on the control's own draws shows the scanner and age cases work (9 and 10 of 10). A real link of ADNI's size (.056) is never falsely explained (9 of 10) and rule N reads 'neither' in about 8 of 10. But every set reaches 'does not explain' in only 4 of 10, so the control as written fails. Options (a) keep, (b) judge by rule N's verdict, (c) a stronger real link wait for the user. Nothing submitted.
- **8 Dec, about 18:40: stage 164's rules written (section 6): is the autoencoder's NfL link scanner or age left over?** Stage 159's test is rerun on AE20 with each of three sets also removed: scanner cells (site × phase, T1 × FLAIR protocol, field × phase), each scan's quality (noise, spread, skewness, position, mask volumes and Dice) and age as a spline with sex and APOE4 interactions. A set explains the link if it halves it, beats 20 shuffled copies of itself and leaves p < .05 in at most 1 of 3 seeds (rule E; rule N reads scanner, age, both, jointly or neither). Described: which view (T1 or FLAIR) carries it. A synthetic control (S164) with planted cell, age and real links runs first on the PC. Nothing built or submitted.
- **8 Dec, about 18:25: stage 159 read (section 6). Beyond FreeSurfer's whole table at 2 mm, the contrastive code carries no detectable marker information; the autoencoder carries NfL.**
  - P: none found, underpowered (no crop linked to any marker).
  - H: unresolved (C20: 0 of 10 markers in every seed).
  - V: partly, with the autoencoder ahead (AE20: NfL in 3 of 3 seeds, partial R2 about .06).
  - G: absent for all ten markers.
  - Power limits it: 270–470 subjects per marker, so the median detectable effect is .05. The resubmission's F kept 253 of 255 columns, after the first run (F = ICV only) was stopped and the filter fixed.
- **8 Dec, about 15:35: stage 159's synthetic control passes (4 of 4), after the user's amendments (a), (b), (c') and (d) (section 6).** The changes:
  - (a) the planted marker sits on burden's own part, at partial R2 .05;
  - (b) and (c') the image is read through the crops, each crop by its top 5 T1/FLAIR canonical directions beyond F;
  - (d) part B's own test runs only on crops associated marginally.
  Results: m_burden in 9 of 10 codes and in the L crop (regional in L, own q .004); no false positives. The submit's dry run passes every check. Waiting for the user's OK to submit `burden-s159` (CPU).
- **8 Dec, about 15:10: stage 159 built; its synthetic control fails, so nothing is submitted (section 6).** m_burden is found in 2 of 10 M10 codes (need 8) and not in the image, with no false positives. Burden's own part is only .29 of it, so the planted signal is about .013. L's top-5-by-variance directions miss focal signal, worst for the whole image. Options (a)–(c) are written for the user; the ADNI design is unchanged until they choose.
- **8 Dec, about 14:30: stage 159's rules written (section 6): marker information beyond FreeSurfer at 2 mm.** The user wants to know whether the contrastive code keeps marker-relevant features that are not FreeSurfer volumes, and where in the image they are. Each code's content after the whole FreeSurfer table, age, sex, APOE4 and acquisition are removed is tested against ten markers (plasma, CSF, tau PET) with stage 147's tests and a strong base: P (the image itself), H (the 2 mm contrastive codes), V (against stage 157's 2 mm 20-unit autoencoders), then G (which crops hold each carried marker on their own). A synthetic control with a known answer runs first on the PC. Nothing built or submitted; the job needs the user's OK and stage 157's 2 mm autoencoders.
- **8 Dec, 13:58: stage 156's step A on ADNI separates nothing (from the job's log; the job is still on GEO16);
  stage 158's rules written (section 6).** ANAT gave 1 piece (VENT, in V and CB) and GEO8 2 (GLOBAL, VENT): by A156
  neither separates, so the gate, codes, step C and D-ADNI do not run. The crops read the measures well raw, but
  each group's own part after all six others is under .10 almost everywhere. The bank's registration is rigid only
  (`reg_aladin`, `rig_only_flag`), so volumes are not warped away. Stage 158 asks the less strict question: each
  column minus only the shared atrophy scores (k = 1 primary), with a synthetic control first. Nothing submitted.
- **8 Dec: the user set the default ADNI resolution to 2 mm or 1 mm** ("we need to by default work on 1mm or 2mm
  only"). New ADNI stages use the 2 mm (96³) exports and stage 144's 2 mm autoencoder; 3 mm (64³) results and the 16³
  autoencoder are references, and conclusions resting on them should say "at 3 mm". No 1 mm model exists yet.
- **8 Dec, 23:26: stage 157 step 3's seeds submitted on CREATE (section 6)** after the user said "Yes, submit
  seeds": seeds 42, 1 and 2, each three chained 48-hour links (jobs 39163180–39163190); `wait_s157c.sh seeds` copies
  each export to Run:ai. About 38 hours per seed once running.
- **8 Dec, 20:07: stage 157's smoke rerun (allocator setting) passes (section 6).** Peak 57.42 of 80 GiB on
  nvidia-smi (72%); torch allocated 50.7, reserved 56.9 GiB. 5.71 s/step, projected 38.4 hours per seed, inside one
  48-hour link. The resume worked at 1 mm. The three seeds wait for the user's OK.
- **8 Dec, 18:25: stage 157 step 2 done (precondition C holds at 1 mm and 2 mm) and the smoke run read: the rule
  says stop** (section 6). Peak 73.63 of 80 GiB on nvidia-smi (92% > 90%); torch allocated 50.7 GiB, the rest is the
  caching allocator's held blocks. 5.3 s/step, about 35 hours per seed. Step 3 returns to the user.
- **8 Dec, 15:15: stage 157's smoke run submitted on CREATE (SLURM job 39155731), after the 1 mm bank was copied
  there (15 files, every sha256 equal; section 6).** The user chose CREATE's 80 GB A100s for step 3 ("Use SLURM 80
  GB") and said "Yes, copy and smoke". The seeds need the smoke to pass and the user's OK.
- **8 Dec, 13:27: stage 157 step 2 submitted as `burden-s157-ae` (section 6): six 20-unit autoencoders, 1 mm and
  2 mm.** The user chose steps 2 and 3 despite R1 ("Train at 1 mm anyway"), set the autoencoder at 20 units (rules
  amended before any result), and said "Yes, submit step 2". Step 3 needs about 62 GiB at 1 mm (measured on the PC,
  extrapolated); Run:ai's A100s have 40 GB, so its route (SLURM's 80 GB A100s, which means moving ADNI data, or
  activation checkpointing under new rules) is the user's decision. Nothing for step 3 is submitted.
- **8 Dec, 10:38: stage 157 step 1 read (section 6). No gain at 1 mm: rule R1 says steps 2 and 3 are not
  proposed.** The job ended 10:29 (bank 83 GB, identity check passed); `wait_s157a.sh` copied the check back at 10:38.
  The replica of stage 130's 2 mm side holds (26 of 26 cells, largest difference .0000). Whole image, linear, 2 mm →
  1 mm, T1 | FLAIR: thickness +.004 [−.003, .012] | +.001 [−.005, .007], hippocampus −.004 [−.009, .001] | −.003
  [−.009, .003]; every cell under .02. No described target gains; FLAIR wmh is lower at 1 mm (−.013 [−.019, −.007]).
  The user can still choose steps 2 and 3.
- **8 Dec, about 09:35: stage 157's rules written (section 6): a 1 mm bank and its check (rule R1, the gate), then a
  1 mm autoencoder, the recipe trained at 1 mm and stage 144's comparisons at 2 mm against 1 mm.** The user asked to
  train both models at 1 mm and rerun the comparisons, then said "Yes, write rules". Step 1 is built (8 tests pass) and was
  submitted 09:38 as `burden-s157-bank1mm` (CPU only), after the user said "Yes, submit". Steps 2 and 3 cost about 3 and 150–210 A100 hours; each submission needs the user's OK.
- **8 Dec, about 09:45: stage 156's rules written (section 6): region sub-blocks on ADNI at 2 mm.** The user asked
  for a plan for the region idea on ADNI, said "sure let's do that" to rules, and asked for region-agnostic crops
  too. Seven anatomical crops (population masks from the PC's Neuromorphometrics labels) and 8 geometric parcels,
  FreeSurfer measure groups in place of the factors, stage 149's read map unchanged with its ceiling run on the
  measures first, then the 2 mm contrastive codes against the 2 mm autoencoder. No training; nothing built yet; the
  Run:ai job needs the user's OK.
- **8 Dec, about 08:15: stage 154 read (section 6). Most of stage 141's gap was each autoencoder seeing one scan;
  the autoencoder's own left-over is each scan's brain geometry.** Every replica holds (A0 75 of 75, A 8 of 8, B
  6 of 6). P2 sees it. **V partly**: with both scans the 64³ autoencoder's G falls from .140 to .062 [.045, .078] and
  the 16³'s from .103 to .005 [−.008, .018]; both autoencoders with both scans leave none (−.042). **D concentrated, N
  named by geometry (nuisance), X scan-specific** (S .48 against the contrastive left-over's .01).
- **8 Dec, 00:27: stage 154 submitted as `burden-s154`** (CPU only), by `after_148.sh` once stage 148's log ended
  with DONE (00:19) and Run:ai worked. Every check passed and the copies match the PC's. `wait_s154.sh` watches it
  (log `causal/stage154/wait.log`). It reads the rules once A0's `synthetic.json` exists; A0 still waits for the PC.
- **7 Dec, about 23:00: stage 154's ADNI job approved ("Yes, after 148") and queued behind stage 148.**
  `causal/stage154/after_148.sh` (PID 3439857) reads stage 148's cluster log every five minutes. When the log ends
  with DONE and Run:ai works, it runs `submit_s154.sh`. **The Run:ai token on aicheadnode had expired at 22:59**:
  nothing can be submitted until the user runs `runai login` there. Running jobs and the watchers do not need it.
  The user logged in again at about 23:02 ("Done, logged in"); the job listing works (`burden-s148` Running).
  Stage 148 at 22:59 had finished Cx's B10, with three of Cx's bases left (about two hours at its pace so far).
- **7 Dec, about 22:57: stage 154 built (section 6); part A0 queued on the PC behind S16's grid.** The user said
  "Yes, build it". `causal/stage154/both_views.py` with stage 148's pinned modules; 19 stand-in tests pass.
  `run_a0.sh` (PID 3437769) waits for S16's grid and never runs beside stage 155's `run.sh` (each waits for the
  other), then runs A0 (about 30 minutes) and rule P2. The ADNI job's scripts are ready, not submitted: they need the
  user's OK and stage 148's end.
- **7 Dec, about 22:45: stage 154's rules written (section 6): the both-scan gap and the autoencoders' own left-over.**
  A desktop session read stage 148's log while the job runs and found that stage 141's gap gives each autoencoder
  only its own scan. The user asked why the swapped arm finds associations ("i would have guessed if there was no
  contrastive learning a decent amount of the autoencoder code would be spent on style"), then said "Yes, draft
  rules". Part A0 (the synthetic control) runs on the PC; parts A and B are one CPU Run:ai job after stage 148,
  with the user's OK. Not built.
- **7 Dec, about 18:15: check S16's rules written (section 5), not started.** The user said "Write the rules" to the
  batch-size simulation proposed in this session. It asks whether the batch's resolution decides which own parts
  InfoNCE keeps (T2's mechanism; S6b's batch-256 test was confounded by epochs).
  - Part A uses fresh samples, which remove finite data, and splits a batch of 2,048 into batches of 32, which
    separates the negatives from the samples per step. Part B runs code batches at ten times the data, part C the
    tightest coupling at less reading noise, and part D reads label-free signals on every code.
  - 168 new CPU runs. The code (`spectral/resolution_sim.py`) and the run need the user's OK.
  - About 18:25: **revised before any code or result** ("Yes, amend S16"), after the user's point that a batch of
    2,000 cannot be trained on 3D MR images. The batch of 2,048 stays only as a probe. Added what a 3D trainer can
    run at batch 32: a momentum queue (2,047 negatives, fresh samples) and a memory bank of every other subject
    (fixed sets). Part B now runs at N = 400 (about ADNI's training set), 2,000 and 20,000, at s = .3 and .4. 246
    new runs.
  - About 18:35: **cut to its core** ("Yes, cut it down"), after the user asked "is this really a good plan? what
    are we even trying to do? seems slightly overcomplicated". One question: do the negatives decide? Fresh samples
    at s = .4 with batch 32, batch 2,048 (a probe) and batch 32 plus a queue of 2,047 negatives (what a 3D trainer
    can run); the last two also at s = .8. 30 runs. The other parts wait until this result says they are worth
    asking.
  - About 18:40: **corrected: ADNI's encoders train on 1,121 subjects** (1,121 / 275 / 156 training / validation /
    test); 826 is stage 112b's subset with covariates. The 18:25 revision's "about 395 subjects" and "N = 400 (about
    ADNI's training set)" were wrong; the core's follow-up now names ADNI's size.
  - About 22:15: **built and started, with the user's OK** ("okay let's try s16"; a desktop session). Run order:
    1. the replica of S6's `ordinary_w10_s0`;
    2. one batch-2,048 run alone;
    3. the 30 runs and 12 untrained floors;
    4. `spectral/s16_report.txt`.

    Section 5 has the implementation notes. It also has a described check added before any run, because
    completeness alone cannot tell a trained code from an untrained one.
- **7 Dec, about 11:10: stage 145's rules written (section 6), sub-blocks from regions.** The user said "i dont need
  the blocks to completely isolate each factor … we need to start trying to identify sub-blocks or how different parts
  of the image relate to the code", then "Include crop training". Step A (which pieces stage 137's four crops can
  separate) and step B (the pieces found in existing codes from each crop regressed on the code, labels only scoring)
  run on the PC. Step C (one 8-unit block per crop) is built only if A finds at least 5 pieces, and its A100 job
  needs the user's OK.
  - About 13:10: **step A read: rule A works, 5 pieces as expected** (section 6). The octant grid separates none of
    the brain-wide factors.
  - Step B is scoring on the PC: M10, AE10 and the floors, then C8 (bundles built for this stage), then C32's map.
  - Step C is built: `crop_warm.py`, 8 tests, a 200-step smoke run, and `submit.sh`, whose `DRY=1` checks all pass.
    Implementation notes are in section 6, written before any run.
  - 13:03: **step C submitted as `burden-s145-crops`** (one A100, seeds 81–85 side by side) after the user said "Yes,
    submit". `submit.sh` passed every check and copied `crop_warm.py`, `crop_masks.npz` and `job.sh` into the cluster's
    `stage145/`. All five runs started with the PC's boxes and cells. `wait.sh` is watching (`causal/stage145/wait.log`)
    and starts `score.sh` once the runs are copied back.
  - About 13:15: **step B read as written: rule B 0 of 5, "it does not", but the rule's 1% component cut is the
    cause.** M10 codes keep only 3–8 of their 10 components after it, and lose own parts they hold (s67 T1: ventricle,
    burden and temporal .86/.67/.91 whole, .06/.11/.17 after the cut). A revision keeping every component is the
    user's call; C2 would use it too.
  - About 14:00: **step B rescored under revision 1 (every component kept; the user said "Yes, rescore"). Rule B is
    still 0 of 5, but the map fails its ceiling: with the seven true factors as the code it also recovers 0 of 5.**
    - So rule B says nothing about the codes. The M10 codes hold every piece's targets (medians .65–.98) and are
      close to linear (linear R² .79–.94).
    - The map's linear, variance-weighted fit of each crop's image does not span that crop's factors. V and L never
      share a direction at cos .9, T's subspace sits inside C's, and each crop's rank is a factor short.
    - C2 uses the same map, so only C1 can show what crop training gives. Step B had no ceiling; any successor map
      needs one.
  - About 17:45: **step C read, rule C1: 0 of 5 runs pass, "it does not".** The T and C blocks learn; the V and L
    blocks barely train (L has 8 visible cells, V 44). Sulcal, thickness and brain are missed and burden sits at
    the line. The whole 32-unit crop code is incomplete in all 5.
  - About 18:05: **rule C2: 0 of 5, both as written and under revision 1, "it does not"**. The map fails its ceiling,
    so this says nothing about crop training; stage 149's C3 is the reading that counts.
- **7 Dec, about 20:30: stage 153's rules written (section 6), the reversed read map.** After stage 152 failed its
  ceiling, the user said "Yes, draft rules".
  - Each crop's subspace is now the code directions its image depends on once the whole code is known. Candidates
    come from a decoder's averaged gradients (code → the other view's crop features). A candidate is kept when the
    crop reads its unique part (what the rest of the code does not explain) at .10 or more: step A's rule, with
    the code's directions in place of the factors.
  - Stage 149's intersections, peeling and scores are unchanged. The same ceiling gate (rule E1) comes first, then
    M10 (rule E2, 8 of 10), then part B on stage 151's parcels (rule E2p) if the gate passes.
  - Not built yet; about 9–10 hours to run, the ceiling within the first hour.
  - The user asked whether the whole image could be added as a crop to catch brain + lr in stage 151. It is not
    added: it shows every factor, so no piece changes and the intersection only gets one more subspace.
- **7 Dec, about 18:20: stage 152's rules written (section 6), a conditional read map.** The user asked "is there a
  further way to improve this", then said "Yes, draft rules". Stage 149's map counts raw readability, so crops
  read directions of factors they do not show (in its ceiling, ventricle's direction tilts toward thickness, burden
  and temporal: coverage .57 where the best single direction gives .83). Each piece is now what every crop in its
  signature reads beyond the crops outside it, and narrower pieces are peeled out of wider ones. Same ceiling gate
  (rule D1: 5 of 5 = conditioning fixes the map), then M10 (rule D2, 8 of 10). Part B repeats it on stage 151's
  parcels if part A's gate passes.
  - **Built about 18:30; `causal/stage152/run.sh` started 18:31**, queued behind stage 151. The toy test passes:
    stage 149's map loses the leaked factor there and the conditional map recovers every piece.
  - About 19:00: **read. Rule D1: the conditional map fails its ceiling**, 3 of 5 in (a) and (b), against stage
    149's 4. Ventricle is fixed (coverage .81–.83), but brain comes out empty and thickness + lr + sulcal falls
    short. "Beyond the crops outside" also counts factors a crop shows more clearly than those crops (T and C read
    brain at .88–.90, V and L at .57–.68). The narrower pieces then fill the 7-unit code and peeling empties brain.
    No code is read; part B does not run. Proposed next (not agreed): reverse the map, code → crop dependence.
- **7 Dec, about 17:50: stage 151 taken (this session): crops chosen without the factors.** The user
  asked "can you create crops that are more agnostic to the underlying latent features?". `causal/stage151/parcels.py`
  built two label-free parcellations of the 84,295 voxels that vary across training subjects (no factor read):
  `geometric` (k-means on coordinates: 16 compact wedges and a core, 5,018–5,889 voxels) and `covary` (k-means on
  voxel intensity profiles, each image z-scored: 16 parcels, 3,462–13,021 voxels, which come out as concentric
  shells split by hemisphere). Figure `causal/stage151/render/parcels.png`.
  - **Rules written about 17:55 (section 6), the user's "Yes, draft rules".** Step A on the 16 geometric parcels
    (rule A151: as many pieces as the hand-drawn crops?), then stage 149's read map on them, gated on the same
    ceiling (rule B151: does M10 carry them?).
  - **Built about 18:00; `causal/stage151/run.sh` started 18:02**, queued behind stage 145's `score.sh`. Parity
    check first; results in `causal/stage151/summary.txt`.
  - About 18:50: **read. Rule A151: 5 pieces, as many as the hand-drawn crops** (brain + lr | thickness + sulcal |
    temporal | burden | ventricle; 32 parcels separate all 7 factors). **The gate fails**: 2 of 5 from the true
    factors, 0 from the perfect code. No direction is common to all 16 parcels for brain + lr. No code is read.
- **7 Dec, about 14:20: stage 149's rules written (section 6), a replacement for stage 145's step B map.** The user
  said "Yes, draft rules". Each crop reads the whitened code (kernel ridge from the crop's features, the directions
  it reads at held-out R² .10 or more), then step B's intersections and scores, unchanged. It must first recover at
  least 4 of 5 pieces from the true factors (and from a perfect 10-unit code), or no code is read. Rules B2 (M10)
  and C3 (the crop codes).
  - About 14:35: **gate passes,** 4 of 5 from the true factors and a perfect 10-unit code (ventricle missed;
    step B's map gets 0).
  - About 15:10: **rule B2: 2 of 4 carried, "it does not".** M10 recovers thickness + lr + sulcal 10 of 10, temporal
    9, burden 7 (one short), brain 1. The trained codes have more crop-readable directions than factors, which
    lowers purity. The region-to-code table shows step A's pattern for thickness + lr + sulcal, burden and temporal.
    C3 (crop codes) runs in stage 145's `score.sh`.
  - About 18:05: **rule C3: 2 of 4 carried, "it does not".** The crop codes recover thickness + lr + sulcal and
    temporal in 5 of 5, brain and burden in none: the same two pieces as M10. Their crops read far more directions
    than step A has factors (T 16 against 5).
- **8 Dec, about 00:25: stage 148 read (section 6). S survives (12 of 19; 11 of 18 without conversion), W partly
  (C1 16 against A1 13).** But the contrastive arms leak (the autoencoders predict .42 of C147's content directions,
  .20 of C1's; A1 .05), so survival is a loose upper bound. The CSF and tau markers do not survive in C147. Each code
  holds a little disease-severity signal the other lacks; contrastive-specific clinical information is not shown.
  A3e updated.
- **7 Dec, 17:45: stage 148 amended** (Cox under acquisition bases), after C147's strong+acq count but before its labels.
- **7 Dec, 13:42: stage 148 submitted as `burden-s148`** (two 64³ autoencoder seeds, then the strong-base, swapped and
  acquisition arms).
- **7 Dec, about 13:26: stage 147 read (section 6). Tested directly, the content is associated with cognition,
  diagnosis, CSF and tau PET, and conversion** (19 of 29 at q < .05, partial R² .01–.06; my expectation of none
  was wrong). The caveat: the base is only the autoencoders' top 10 components, and stage 146's flexible base
  found nothing. Next: a strong-base check.
- **7 Dec, 13:18: stage 147 submitted as `burden-s147`** (the direct, power-calibrated tests of the content).
- **7 Dec, about 13:03: stage 146 read (section 6). No family adds:** prognosis, tau PET and CSF, neuropsychology
  and traits are all partly, with means ≤ 0. The contrastive-only content carries none of them.
- **7 Dec, about 13:00: the 2 mm autoencoder's images drawn** (`causal/stage144/render/out/ae96_*.png`, per-subject
  slices of three held-out subjects, on the PC with the user's OK). Median R² inside the brain is .66 (T1) and .58
  (FLAIR), against the 64³'s .69 and .62; at 16³ it is .78 / .71 against .76 / .71. The rebuilds are smooth: the
  ventricles and the brain's outline survive, while sulci, cortex and white-matter detail do not, as at 3 mm.
- **7 Dec, 12:56: stage 146 submitted as `burden-s146`, and the 2 mm image job as `burden-s144-images`,** after the
  user said "yes" to both. The ten tables went to `adni/stage146/tables/`, checksummed.
- **7 Dec, about 12:53: stage 146's rules written and its code ready (section 6), not submitted.** It asks whether
  the contrastive-only content adds prognosis, tau PET and CSF, finer cognition or person traits to both
  autoencoders. It needs the user's OK to copy ten of their ADNI tables to the cluster.
  - Also ready, not submitted: the 2 mm autoencoder's images (`causal/stage144/render/`), stage 115b's render.py
    at 96³. The user asked "can i see a 2mm image from the autoencoder?"; three held-out subjects' slices would
    come back to the PC, which needs their OK as on 4 Dec.
- **7 Dec, about 11:01: stage 144 read (section 6). At 2 mm the autoencoder misses no more of the contrastive
  content; the gate proposes no 1 mm.**
  - G2, the gap shrinks: +.140 at 3 mm, +.069 at 2 mm. The 2 mm seeds agree less, and the 2 mm autoencoder
    predicts as much as the 64³. What the other seeds add beyond the autoencoder is .16 at both resolutions.
  - O2, no difference on own parts (D −.008). J2 partly, with points near 0.
  - Every subject's FLAIR is 3D. Replicas exact.
- **7 Dec, about 10:45: committed f72270a and pushed** (`fork/temporal009-attention-full-width`), at the user's request.
  It holds stages 120–144's code and text summaries, HANDOFF and `paper/CLAIMS.md`: 194 files, outputs ignored as
  before. Left out: the per-subject reconstruction images (stages 120 and 115b's follow-up); codex's in-progress
  edits; `paper/theory-matched-width-draft.tex`, whose edits are not this session's; LaTeX build files;
  `bank_causal_nofield_sections4`; stage 88's `.err`.
- **7 Dec, 10:38: stage 144 submitted as `burden-s144`** (one A100 job: the FLAIR count, the 2 mm autoencoder, then
  the paired 3 mm / 2 mm comparisons); `wait_s144.sh` watches it from the PC.
- **7 Dec, about 10:29: stage 143 read (section 6). The contrastive-only content is diffuse and unnamed, and not
  nuisance.** Top three directions .39–.42 of it (D partly). Its first direction is read best by FreeSurfer
  anatomy, at only .14–.18 (N unnamed). Acquisition, scan statistics and geometry add ≤ .03 beyond anatomy. The
  T1 map shows a band in the deep white matter above the corpus callosum. My expectation (shared nuisance) was
  wrong.
- **7 Dec, 10:23: stage 143 submitted as `burden-s143`** (3 mm). The user wants everything run at a higher resolution
  ("that's where the fine information is"): stage 144, the 2 mm step, is claimed; its rules come next.
- **7 Dec, about 10:08: stage 143's rules written (section 6):** naming stage 141's contrastive-only content (labels and
  voxel maps). The user also asked the resolution of stages 141 and 142: 3 mm (the 64³ bank), the 16³ autoencoder at
  12 mm cells.
- **7 Dec, about 10:02: stages 141 and 142 read (section 6). The autoencoder misses some of ADNI's contrastive content;
  the clinical targets do not show it.**
  - 141, M misses some: the 64³ and 16³ autoencoders leave G +.140 [+.125, +.154] and +.103 [+.092, +.114] of
    the 20-unit codes' reproducible content, about what they leave on the synthetic bank (7–15%). My expectation
    (holds it all) was wrong.
  - 142, J partly: added jointly, the chart adds +.008 and −.001 on average over MMSE, the four plasma markers,
    diagnosis and age (intervals past ±.02). Hints only on diagnosis and MMSE (+.04 to the 64³).
  - What the extra content is remains open: no FreeSurfer measure, plasma marker or age shows it.
- **7 Dec, 09:52 and 09:53: stages 141 and 142's ADNI parts submitted as `burden-s141` and `burden-s142`** (one CPU
  job each), after the user said "Yes". Every check passed; `wait_s141.sh` and `wait_s142.sh` watch them from the PC.
- **7 Dec, about 09:25: stages 141 and 142's synthetic controls read (section 6): both see the known gap.** 141's
  P: the autoencoder lacks 7–15% of the contrastive code's reproducible content, 73–77% of it the factors'
  own parts. 142's Q: the contrastive code adds +.25 on burden (and +.16–.18 on sulcal); the autoencoder adds
  at most +.01 on any factor. The ADNI parts (`burden-s141`, `burden-s142`) wait for the user's OK.
- **7 Dec, about 09:00: stages 141 and 142's rules written (section 6).** 141 predicts each code from the other (no labels),
  against what another seed of its recipe predicts. 142 asks whether the chart predicts what the autoencoder's
  prediction of a clinical target leaves, and the reverse. Each checks its statistic on the synthetic bank first
  (on the PC), where the autoencoder is known to miss burden's own part. The ADNI parts are one CPU job each and wait
  for the user's OK.
- **7 Dec, about 09:05: stage 140 read (section 6), 2 mm against 3 mm on the own parts. W and R unresolved: the gate
  proposes neither a 2 mm autoencoder nor 1 mm.** The 2 mm codes read the table's own parts +.024 [+.011, +.037]
  better (every seed apart, under the +.03 the rule needs). wmh's own part from T1 rises from −.002 to +.048
  (Δ +.050 [−.009, +.107]), far from the .10 that "shared" needs. The 2 mm image reads no more than the 3 mm
  one: the small gain is the network's. Replicas exact.
- **7 Dec, 08:55: stage 140 submitted as `burden-s140`** (one CPU job; `wait_s140.sh` watches it from the PC).
- **7 Dec, about 08:35: stage 140's rules written and its code ready (section 6).** It reads stage
  139's own parts from stage 131's 2 mm codes against the same seeds at 3 mm. Rule W asks whether wmh's own part
  becomes readable from T1 (shared); rule R asks whether the 2 mm codes read the table's own parts better. Either
  would propose a 2 mm autoencoder; otherwise neither that nor 1 mm is proposed. The user said go at 08:54.
- **7 Dec, about 08:00: stage 139 read (section 6), the own parts of FreeSurfer's measures on ADNI. Parity again.**
  - Rule O is partly, on the autoencoders' side. With the table's top 5 components removed, the autoencoders read the
    38 readable own parts +.022 [+.001, +.043] (64³) and +.030 [+.006, +.051] (16³) better than the 14-unit chart.
    Against the 32-unit contrastive code they are .01–.02 lower. They sit inside the contrastive codes' spread.
  - The synthetic own-part deficit does not transfer to ADNI. The only own part like the synthetic burden, wmh in
    FLAIR (the image .29), is FLAIR-only, and the chart (.03) and the 64³ autoencoder (.01) both miss it.
  - Replicas exact. Expectation: the verdict right, its sign wrong (I expected the autoencoders slightly behind).
- **7 Dec, 07:46: stage 139 submitted as `burden-s139`** (section 6), with the user's "Yes" after seeing its rules.
  One CPU job; `wait_s139.sh` watches it from the PC (log `causal/stage139/wait.log`).
- **7 Dec, 01:50: stage 136 read (section 6), the 16-unit synthetic autoencoder. The objective, not the width.**
  - Rule W: width does not close the gap. The bias is +.090 in T1 and +.111 in FLAIR over C16, against +.10 to +.13
    at 8 and 10 units.
  - Rule K: it still loses three own-part directions (median 3, against 0 for C16).
  - Lesion burden's own part is never read (−.08 / −.03). AE16 is complete in 0 of 5 codes and still carries style
    (.86).
  - Both replicas pass. The rerun was not preempted.
- **6 Dec, 23:45: stage 138 read (section 6), FreeSurfer's whole table from ADNI's codes.** The replica of stage 134
  is exact. 254 measures entered and 192 are readable.
  - **S (view symmetry) is unreadable.** The two scans differ too little across structures: the gaps spread .055,
    and the rule needs 2 × .038. Described: the contrastive slopes are −.03 to +.07 and the autoencoders' +.21 and
    +.36, the predicted direction.
  - **G is partly by the letter, with no deficit on small structures** (the smallest third's mean d is −.004 for
    both autoencoders).
  - The autoencoders are within .02 of the 14-unit chart in every family.
  - A readout fitted on one scan's contrastive code works on the other's (ratio .90–1.07). The separate per-scan
    autoencoders need a fitted map, and then reach .78–.93.
- **6 Dec, 23:34: stage 136's rerun and stage 138 submitted** (section 6). The user logged in to Run:ai again and
  said "Yes I've logged in do what you need to do". The rerun is `burden-s136-ae16-r1` (A100). Stage 138 is
  `burden-s138` (CPU, with UCSFFSX7 copied to the cluster's `adni/stage138/`, where it stays). Watchers for both are
  running on the PC.
  - The paper's claim list is started in `paper/CLAIMS.md` (the first step of "freeze the claims"). It has 29 (after stage 142)
    claims, each with its stages and a status, plus 4 limits and what is not claimed. Section 4 and section 7 here
    predate stages 99–138; the claim list supersedes them for the paper.
- **6 Dec, 20:10: the user's plan.** Stage 137 is closed as a limit. Stage 136's rerun is approved, but its first try
  stopped at the checks because Run:ai's login on aicheadnode had expired; nothing was moved or submitted, and it
  waits for the user's `runai login`. Then: freeze the paper's claims, and run more ADNI comparisons ("I think we can
  do better on the ADNI stuff").
- **5 Dec, 21:10: stage 136's job was preempted; no run finished (section 6).**
  - At 19:30 Run:ai moved the job to another node ("bin packing"). The runs were at steps 10,000–14,000.
  - The restarted pod ran stage 123's job.sh from the top, and each ae_bank.py stopped on its first-attempt run folder
    ("exists"). The job ended "Completed" with nothing finished, and the restart overwrote the five training logs.
  - About 1.6 A100-hours were lost. Nothing was scored.
  - A restart-safe rerun is ready (`resubmit_s136.sh`) and needs the user's OK.
- **5 Dec, about 19:00: stage 137 stopped at its geometry gate (section 6), region crops on the main bank's images, at
  the user's request.**
  - The cortex and temporal crops show what S13 assumed. The lesion crop leaks brain size (R² .53 even as the thinnest
    shell), because the "fixed" lesion's position follows the white matter (offset correlations with brain size up
    to .67).
  - The ventricle crop also leaks brain (.16), at its outer shell.
  - Two failures under the rule fixed before, so nothing was trained.
- **5 Dec, 17:54: stage 136 submitted** (`burden-s136-ae16`, a 16-unit autoencoder against stage 99's 16-unit codes;
  the user said "Submit it").
- **5 Dec, 17:00: stage 135 read (section 6), how much of stage 123's synthetic adjustment gap comes from lesion
  burden, at the user's request ("Is all the synthetic gap really coming from the lesion??").**
  - No. Supplying the true burden factor closes .55–.59 of the autoencoder's extra bias, and burden's own part alone
    .32–.42. The rest comes from other own parts the autoencoder under-reads in every code (three directions below
    .40 in all 20): thickness, sulcal width in T1, and ventricle and temporal in FLAIR.
  - Given every true factor, the two objectives' biases match (.002–.005 against −.006 to .000): style costs nothing,
    and the gap is all missing content.
  - Complete and failing contrastive codes have the same covariance spectra, so collapse diagnostics cannot flag a
    failure.
  - Stages 133–134's one-factor reading is withdrawn. All replicas are exact.
- **5 Dec, 15:21: stage 134 read (section 6), stage 105's anatomy readout on the autoencoders, at the user's
  request.**
  - The 64³ autoencoder reads ADNI's anatomy about as well as the matched-width chart: icv and ventricles within
    .03; small deficits in brain (T1, −.07), hippocampus (T1, −.09) and WMH (FLAIR, −.09); none in thickness. The
    16³ one reads WMH better than the chart.
  - No ADNI factor is dropped by one objective and kept by the other, so the causal parity is expected. Stage
    133's claim that the autoencoder loses the weak factors is withdrawn.
  - The replica of stage 105 is exact.
- **5 Dec, 15:05: stage 133 read (section 6), why the synthetic autoencoder's causal disadvantage does not transfer to
  ADNI, at the user's request.**
  - Not missing view-specific variation: ADNI's autoencoder is as view-specific as the synthetic one (cross-view
    R² .64 against .70), and ADNI's images are less shared than the synthetic ones (.42 against .59).
  - Not a blind benchmark: removing a code's ventricle direction moves it by .11.
  - On the synthetic bank the autoencoder drops lesion burden, a shared, low-variance factor the tasks weight
    fully. On ADNI the weak factors (WMH, mostly FLAIR-only; thickness, invisible at 3 mm) are missed by both
    objectives, and both keep the large shared anatomy.
  - Z-scoring removes the synthetic gain but not bias or noise (rule Z).
- **5 Dec, 10:46: stage 132 read (section 6), stage 112b's confounding benchmark on the 64-, 256- and 512-unit
  codes, at the user's request.**
  - Their 32 shared directions remove the same share of simulated anatomical confounding as the narrow codes:
    .38 / .36 / .33 against .37 (all subjects, task G). Their twins remove .14 and .19.
  - Fourteen directions remove about .06 less.
  - Stage 112b's sets replicate stage 122 exactly.
- **4 Dec, 20:10: stage 127 read (section 6), 512-unit ADNI codes, at the user's request.** Rule Y levels off:
  the calibrated width is 17.01 at 512 units against 16.78 at 256 (+0.24; seeds +0.09, +0.49, +0.65). The gain per
  doubling has fallen from 3.1 to 1.4, 1.1, then 0.2, so ADNI's shared width plateaus at about 17.
- **4 Dec, 16:23: stage 129 read (section 6), the 64- and 256-unit codes charted with the method's chart at 14 and
  17 units, at the user's request.**
  - Nothing the autoencoder lacks: Aβ42/40 reaches at most 3 of 6 seed-views.
  - The kernel test's NfL returns (5–6 of 6 at 64 units, 4 of 6 at 256), so stage 126's loss was power.
  - No plasma marker links the image directly. NfL and MMSE together explain p-tau217's link everywhere.
  - The charts are lossy (worst rebuild error .37–.74), as expected when compressing 30-odd shared directions
    into 14–17 units.
- **4 Dec, 15:27: stage 126 read (section 6), 32 shared directions instead of 14, at the user's request.** More
  directions show nothing the 14-unit autoencoder lacks.
  - p-tau217 stays at 6 of 6 seed-views at 64 and 256 units, and Aβ42/40 stays absent.
  - The kernel test loses NfL (2 and 0 of 6, from 6 and 5): lost power with a wider block, since the linear
    test still finds it in 6 of 6.
  - In the graph NfL–image weakens (shares .14 and .08, from .50 and .22) while image → MMSE firms up.
  - Stage 127 (512-unit codes, `burden-s127-c512`) was submitted 15:17 and trains for about 3 hours.
- **4 Dec, about 14:45: stage 124 read (section 6), the 64³ autoencoder through today's analyses, at the user's
  request.**
  - The reconstruction autoencoder matches the contrastive codes on every plasma-marker result. It relates to
    p-tau217 and NfL beyond age and sex in both views, and its NfL–image link survives flexible adjustment (.82 →
    .81). Its untrained network relates to neither.
  - p-tau217's link to the image is explained by NfL and MMSE together (.94 of 18 contrastive keys), by neither alone
    (.61 each).
  - So the biomarker results describe trained image codes, not contrastive training specifically (as stages 120 and
    122 found).
  - Slide figures for the user's supervisor meeting are in `figures_20261204/` (stages 105–124, the autoencoder
    included). Nothing committed.
- **4 Dec, about 10:25: stage 121 read (section 6), which test is right where they disagree, at the user's request.**
  The linear test's image–NfL and 64-unit image–MMSE links survive with every conditioning node entered flexibly
  (NfL shares unchanged at all four widths; MMSE 5 of 6 graphs), and the flexible test removed a planted artefact
  completely (.70 → .00). So there the kernel test misses links rather than the linear test inventing them. Flexible
  adjustment also turns APOE4–p-tau217 into a kernel-only edge. FCI varies slightly between runs; PC does not.
- **4 Dec, about 10:00: stage 119 read (section 6), MMSE as a sink, at the user's request.** Making MMSE a sink
  changes no adjacency in any of the 320 graphs (PC or FCI, every width); in each consensus the MMSE–image edge becomes
  image → MMSE (its orientation was undetermined and flipped between widths) and FCI's education o-> MMSE becomes
  education → MMSE; at 64 units FCI's one-test NfL–image edge turns to image → NfL. 318 of 320 earlier graphs reproduce;
  2 untrained-twin FCI kernel graphs at 64 units do not, at APOE4–p-tau217 (cause not found). Artifact v6. Nothing
  committed.
- **4 Dec, about 02:45: stage 118 read (section 6), the wide codes, at the user's request.**
  - **Rule W1 keeps at 64 and 256 units.** Beyond age and sex, the codes relate to p-tau217 in 6 of 6 seed-views at
    both widths, and to NfL in 6 of 6 (64 units) and 5 of 6 (256). The twins almost never do (p-tau217 1 of 6 at 256).
  - The 16- and 20-unit codes through the same construction: 2 of 4; their charts 4 of 4.
  - **Rule W2:**
    - the same at 256 units (age, sex, MMSE);
    - at 64 units the image loses MMSE: the kernel test drops it, the linear test keeps it in 5 of 6.
  - No plasma marker is adjacent to the image at any width.
  - Wider twins link MMSE more often. The MMSE–image direction flips between widths, so only the adjacency is read.
  - Artifact version 5 adds the widths to the consensus view.
- **3 Dec, about 15:50: Codex's code audit triaged** (`CODE_AUDIT_20261203.md`, response section at its end).
  Nothing is committed.
  - **Tools fixed; no recorded result changes:**
    - `adni_width.chart` writes subject IDs and the parent's step into chart files. `adni_anchors` and
      `biomarker_graph.load_chart` stop on reordered rows. Older charts still load and are named.
    - `block_graph.linear_p` is rank-aware: a constant column gave p = 2.6e-42 and now gives 1. On full-rank inputs
      it is unchanged (21 of 21 S14 graphs identical).
    - `chart` no longer crashes when every requested width is wider than the shared part.
  - **Stage 114 calibration at ADNI's noise:** see the correction under the stage 114 read above.
  - **No action:** the autoencoder's validation-based epoch choice (it claims no link), and checkpoint resume order
    (deliberate).
  - Cluster jobs load stage-folder copies, so the fixes apply only once a stage copies the new files.
- **3 Dec, about 15:20: training quality of every ADNI code, at the user's question** ("have we tested these results
  for alignment quality etc? how sure can we be that the model is being trained well").
  - Read from warm.py's own evaluation lines, which run every 2,000 steps on validation subjects; step 0 is the
    untrained network. The logs are copied back for 16, 20, 32 (stage 90), 48, 64 (stage 109), 96, 128 (stage 113)
    and 256 units (stage 114), three seeds each.
  - **The objective is learned well at every width:**
    - Cross-view retrieval with the recalibrated gauge, the one the exports use (stage 73): top-1 among all
      validation subjects is .93–.99, against .02–.10 untrained. Among 32 it is .98–1.00.
    - The held-out InfoNCE is 0.32–2.33, against 5.96–9.43 untrained (chance in batches of 32: 3.47).
  - **Widening changes things:**
    - The matching units' cross-view r falls from .82–.89 (16–20 units) to .49–.65 (96–128) and .35–.50 (256).
    - Effective rank rises from 8–10 at 16 units to 22–27 at 256.
    - The centred modality probe on the recalibrated code rises from .50–.54 (chance; 16 units) to .59–.63
      (128–256). Wide codes carry a little view-specific signal.
  - **Memorisation grows with width.** On the stored gauge, training against validation top-1 differs by up to .33
    at 256 units (seed 1: .90 against .58).
  - The stored-gauge validation top-1 swings between evaluations, the known gauge effect (stage 73). The exports use
    the recalibrated gauge.
  - **What this does not show:** that the aligned content is anatomy. That was tested separately: stage 105
    (FreeSurfer anchors above the twin), stage 106 (not the scanner), stage 112b (confounding) and stages 115 and 115b
    (biomarkers).
- **3 Dec, about 15:20: the region bank (the user asked "what happened with the region training?").**
  - It is stage 68 of the `region-bank` worktree. That is not main's stage 68, which is ADNI.
  - The lesion falls in one of three regions, with the region a node ventricle → region ← lr. It was built 24 Nov
    (`bank_causal_nofield_region`: BANK DONE, RESIDUAL DONE), with its rules written.
  - **It was never trained:** none of its five runs (`…causal_nofield_region_abl_codebatch_predict1_c10_20k_s*`)
    exists. The archive shows it waiting for the GPU behind stages 69–71, with the order left to the user; it was
    never scheduled.
  - Its code is uncommitted in the worktree (`bank.py` region mode, `causal_bundle.py --region`, `region_check.py`,
    `region_spots.py`, a `run_pc.sh` block, tests). Running it now would need a new stage number.
- **3 Dec, 15:17: the other session's follow-ups on the cluster** (logs read, not Run:ai's labels, which mislead
  again: "Failed" on runs whose logs say DONE, "Running" with no pod).
  - **Width replication** (`burden-s114r-*`):
    - 128 units: seeds 201–204 DONE (after three attempts each), seed 205 at step 9,600.
    - 256 units: seed 201 DONE, 202 at 19,700, 203 at 18,400, 204 at 4,450, 205 at 2,400.
  - **The chart jobs (`burden-s114-chart-s1`, `-s2`, `-s42`, `-s42-retry`) are crash-looping.**
    - Every attempt (5–8 per seed) stops at building the untrained twin and leaves an empty `floors/`. The job does
      not keep the error output.
    - It calls stage 105's older copy of `adni_anchors.py` (`stage105/`, 2 Dec 07:56, 39,657 bytes), not the newer
      copy stage 112 used for the same step (40,365 bytes). That is a candidate cause, not checked.
  - **The 14-unit autoencoder (`burden-s115b-ae14`):** trained by 15:03; scoring at 2,000 of 2,040 graphs at 15:13.
  - The other session changed `causal/stage115/block_graph.py` and `biomarker_graph.py` at 14:32, for the autoencoder
    job. Stage 115b's results come from the earlier copies on the cluster (`block_graph.py` 39e108261428,
    `biomarker_graph.py` de7ba2556383).
- **2 Dec, 09:16:** stage 105 read (item 83; section 6). It ran on the PC, with the user's OK, after Run:ai refused or
  stranded the cluster job. **H1 works; H2 is unresolved by .005.**
  - Training put FreeSurfer anatomy into ADNI's codes: in every pick and view, 5–6 of the 6 adjusted anchors read
    .10 above the untrained twin. Thickness reads weakly and asymmetry not at all.
  - The method's charts keep that anatomy within .05 on 27 of 28 drops. The 28th is .055, on the faint thickness.
  - The anatomy needs 8–12 units from the 16–20-unit parents, 1–2 under the label-free reading.
  - The codes hold about what 64 image PCA components hold, and site reads weakly.
- **1 Dec, about 11:20:** spectral check S1 started (section 5, predictions written before): a CPU simulation of
  whether curves of well-shared factors push out a less-shared one at the matched width.
- **1 Dec, 10:20:** stage 99 submitted (`burden-s99-c16`, `-c24`, `-c32`; rules in section 6, written before). The
  user asked for it: train too wide, at 16, 24 and 32 units on the main bank (seeds 76–80), to test whether the causal
  estimates get worse past |C| and whether charting down to 7 or 8 units brings them back. Training takes about 4
  hours; a watcher then scores on the PC (`causal/stage99/wait.log`, then `summary.txt`), about 3 hours more.
- **30 Nov, 18:22:** stage 92 A scored; both rules fail (section 6). At 11 units, 5 of 10 quarter-bank codes are
  complete, and the cross-seed pick is one of them. But the label-free width reads 7, one under |C|, so the chart at
  its width + 1 is complete in only 2 of 5. At |C| + 1 it is complete in 5 of 5 (post hoc).
- **30 Nov, 22:40:** stage 93 read (section 6, item 77): unresolved by the letter, and the learning-rate route is
  dropped. Seed 4 was continued 20,000 steps from 180,000 at three learning rates; no arm holds at any checkpoint.
  - 3e-4 ends .020 / .030 above the control (1e-4, the restart alone): under the .05 that counts as faster, and
    about the scatter between one arm's neighbouring checkpoints. No cost.
  - 1e-3 damages the code: its last value falls from .19 / .16 to .07–.12, and brain's T1 R² drops .06.
  - So a larger step does not make the slow repair practical (finding 4).
- **1 Dec, 03:00:** stage 97 read (section 6, item 78): the method end to end on ten fresh seeds (66–75). F1–F4
  work; F5, F6 and F7 are unresolved.
  - Every wide code is complete (10 of 10), the width reads 7 in all, and every 7-unit chart is complete read
    non-linearly. So the pick's 7-unit chart is complete in 120 of 120 triples. The pick itself was not tested:
    every code was complete.
  - One unit wider, 8 of 10 charts pass the linear rule. s68 inherits its parent's thin margin, and s71's chart fit
    is poor. The pick lands on one of those two in 27 of 120 triples (F6, 78%).
  - 7 of 10 charts keep their parent's causal estimates within the tight bounds; the other three's bias is
    .021–.026 higher in T1.
- **30 Nov, 20:35:** stage 96 read (section 6, item 76); every rule works.
  - Charts at exactly |C| are complete read non-linearly in 18 of 18, on both banks; read linearly, 8 of 18. Six of
    the 7 matched-width failures stay incomplete either way.
  - With a non-linear decoder, the charts match the 8-unit runs that held on discovery.
  - So the chart reaches the theorem's conclusion at |C|, and |C| + 1 adds linear readability.
  - `eval.causal.tabular_benchmark` gained `--decoder rbf` (default ridge, unchanged; 12 tests pass).
- **30 Nov, 19:55:** stage 95 read (section 6, item 75).
  - A matched-width failure nearly doubles the effect bias (.06 → .11) and misses about two discovery edges.
  - Charts of complete 10-unit codes keep their parent's estimates (8 of 9), at .077 / .066.
  - R3 is unresolved by .0002: the charts sit .01 above lucky 8-unit codes, the gap their parents already had.
- **10 Dec, 12:31: stage 157 step 4 submitted on seeds 1 and 2; seed 42 resubmitted** (`causal/stage157/NOTES.md`).
  The user asked to check CREATE, then said "yes let's do it".
  - Seeds 1 and 2 finished at 1 mm (11:19, 09:40), and their exports are on Run:ai. Seed 42 never trained: its three
    links failed on 8 Dec within minutes, with no GPU visible on arc-hpc-comp202. The watcher could not see this.
  - Seed 42 was resubmitted at 12:04 (jobs 39205266–39205268, comp202 excluded), and seed 1's two unused links were
    cancelled.
  - Step 4 was amended at 12:31, before any result: seeds 1 and 2 at both resolutions, seed 1 in seed 42's role, the
    reading provisional until seed 42 is done. It was then built (9 tests pass) and submitted as two Run:ai CPU jobs.
- **10 Dec, about 12:35: stage 110 read (item 88; `causal/stage110/NOTES.md`). Rule P: the recipe is stronger.**
  It was scored on 2 Dec at 15:39. The paper-outline session was idle from then until today, so the read is only
  written now.
  - Plain InfoNCE (uniform batches, no prediction term) holds in 0 of 10 seeds at 8 units, and is complete in 0 of
    10 read non-linearly. At the same seeds the recipe holds in 5 of 10 and is complete in 6 of 10.
  - The paper outline (Claude doc, revision 70) now has stages 103, 109 and 110. Its ADNI width lines, written from
    stage 109 on 2 Dec, now give the plateau found by stages 113, 114 and 127: about 17, or about 2 lower at ADNI's
    own noise.
