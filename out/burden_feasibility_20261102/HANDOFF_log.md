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
- **10 Dec, about 12:50: stage 173's rules written (`causal/stage173/NOTES.md`): the user's new ADNI tables.** The
  user downloaded six tables: UC Davis WMH, DTI ROI means, UC Berkeley amyloid PET, vital signs, Hachinski and
  medical history. The user put them in `new_data/` on the PC (excluded from git) and said "pull it to the pc and use
  it". They were copied to `adni/stage173/tables/` on the cluster.
  - Coverage of the 1,552 subjects (counts only): WMH on the subject's own FLAIR 1,417; DTI 1,237; Centiloid within a
    year 1,143; systolic BP 1,445; BMI 1,183; Hachinski 541; medical history 170.
  - Rule F asks whether either objective keeps a measured factor that the other drops (2 mm and 3 mm, matched width,
    acquisition-adjusted targets). Rule L asks whether the new labels name the contrastive-only content. Not yet
    built; the job needs the user's OK.
- **10 Dec, 13:45 and 16:05: stage 157 step 4 read, provisional on seeds 1 and 2** (`causal/stage157/NOTES.md`).
  - Every replica holds exactly.
  - T1 unresolved, K1 keeps, G1 unresolved (ΔG −.014), J1 partly, O1 no difference, D partly, N views differ.
  - The 1 mm codes read FreeSurfer's WMH anchor about .11 better (both views, apart).
  - Given both scans, the 1 mm autoencoder leaves no contrastive-only content (G −.053; 2 mm +.045).
  - Seed 42 has been training on CREATE since 12:31 (job 39205266, arc-hpc-vm063); its three-seed rerun of step 4
    will be the stage's reading.
- **10 Dec, about 13:05: stage 162 read (`causal/stage162/NOTES.md`): longitudinal step 0 on the synthetic main bank.**
  - The gate passes; L1 is unresolved (22 of 29); L2 works only through the autoencoders; L3 fails.
  - A code sees a factor's change about as well as it keeps the factor's own part.
  - The autoencoders keep none of burden's own part. They miss its change entirely, and report a false burden change
    when its causes move.
  - The 8-unit contrastive failures sit just under the line (own .34–.41) and see the change.
  - The ADNI steps still wait for the user's LONI image list and word on the mask tool.
- **10 Dec, 16:36: stage 171 submitted (`causal/stage171/NOTES.md`): untied backbones, run as a test.**
  - Each parcel gets its own pair of backbones on B80's settings (per-parcel batches): 40,000 steps, seeds 166–170,
    read against B80 at 40,000. U171 asks whether the arm passes; D171 asks whether untying adds held entries.
  - CREATE was fully booked at 12:29, so the five jobs went to Run:ai (the user: "sure"). They are queued behind
    stage 172's four D80 jobs; results are expected on 11 Dec.
  - Since 12:33, `causal/stage172/early_b80.sh` has been exporting and scoring stage 172's B80 runs as they finish,
    so R172 can be read tonight. Its exports at 40,000 are stage 171's reference.
- **10 Dec, 16:37: stage 173 submitted as `burden-s173`** (Run:ai CPU; the user chose "Build and run"). It was built
  with 7 tests passing. `wait_s173.sh` reads rules F and L into `causal/stage173/rules.txt`.
- **10 Dec, 17:07: stage 173 read: F partly.** UC Davis FLAIR WMH volume is kept more by the contrastive code at 2 mm
  (T1 .21 against .15, FLAIR .21 against .17, intervals above 0; not dropped). It is the first measured ADNI factor
  one objective keeps better than the other.
  - At 1 mm (described, provisional) it is .32/.33 against .15/.14. The autoencoders stay flat with resolution, and
    the contrastive codes rise.
  - FA and MD: level or unresolved. Centiloid, BP and BMI: unreadable. L: not named.
- **10 Dec, 17:07: stage 175 submitted as `burden-s175`** (Run:ai A100). It trains 2 mm autoencoders at 64 and 512
  units, then reads FreeSurfer's whole table and own parts against stage 150's contrastive codes at those widths.
- **10 Dec, 17:12: stage 174 submitted as `burden-s174`** (Run:ai CPU). It classifies diagnosis and conversion (AUC),
  contrastive against autoencoder at 3, 2 and 1 mm (1 mm provisional).
- **10 Dec, 17:20: stage 174 read: X mixed.**
  - CN/AD: the autoencoder classifies better at 3 mm (.80 against .75); contrastive better at 1 mm (.84 against
    .81, provisional).
  - CN/MCI: contrastive better at 1 mm (+.033). MCI/AD: unresolved. Conversion: not read (23 converters).
  - Same resolution pattern as WMH: the contrastive code rises with resolution, the autoencoder stays flat.
  - FreeSurfer's anchors beat every code on CN/AD (.92) and MCI/AD (.81).
- **10 Dec, 17:25: longitudinal step 1's inputs settled** (desktop session; proposal section 0; no stage number).
  - The brain masks are FreeSurfer's SynthStrip 1.6, default settings, run on each BET output.
    - Reproduced with `freesurfer/synthstrip:1.6` (Docker, the user's OK) on 16 scans: 13 masks identical, 3 off by
      one voxel; all 16 `_brain_stripped` images identical.
    - FSL's BET is no longer installed on the PC (`~/fsl` is gone). Reinstall it before preprocessing new visits.
    - The bank's exclusion rule already drops the few collapsed masks: 15 of 3,567 are under 1.0 million voxels.
  - The user's `new_data_2/` tables (MRI3META, UCD_WMH, ...) replace the IDA image list. Every bank image is 3T.
  - 855 same-visit subjects have another ADNI3/4 session (1,885 sessions). Selected sessions:
    - close 470;
    - progression 95 (MCI → AD 49);
    - stable 418;
    - 915 of the 983 have both views.
  - The subject list for IDA (the user's OK) is `/data/natalia/longitudinal/ida_subjects.txt`, outside the repo.
    The download is about 170 GB; `/data` had 333 GB free.
- **10 Dec, 17:39: FSL's BET reinstalled and checked** (desktop session, the user's OK; proposal section 0).
  - FSL 6.0.7.19's BET only, at `~/fsl` (conda prefix, 574 MB), so `skull_strip.sh` runs unchanged:
    `fsl-bet2` 2111.9 and `fsl-newimage` 2501.4, the builds of Dec 2025, when `~/.profile` got its FSL lines.
  - On the 16 scans of the SynthStrip check, BET's outputs are identical to the stored `_brain` files, voxel for
    voxel and in every header field.
  - So both skull-stripping steps are reproduced. Still unchecked: dcm2niix, reorientation and `reg_aladin`.
- **10 Dec, 18:04: the rest of the ADNI preprocessing chain checked; registration cannot be reproduced** (desktop
  session, the user's OK; proposal section 0). Same 16 scans.
  - dcm2niix: the PC's 1.0.20240202 gives the stored data and orientation in all 16. 8 names differ: parentheses
    kept, and a different protocol field on GE ADNI4 FLAIRs, which has no "FLAIR". Use 1.0.20211006, which made the
    stored files.
  - Registration ran on the GPU (`-platf 1`). The NiftyReg build has only `sm_75` kernels, so the PC's RTX 3090
    cannot run it.
    - The CPU path lands 0.3–2.5 mm from the stored transforms; images correlate .955–.999.
    - Plan: re-register the longitudinal subjects' visit 1 the same way as visit 2.
  - At the user's request, the download list is now image IDs: `/data/natalia/longitudinal/ida_image_ids.txt`.
    - 1,414 IDs, T1 from UCSFFSX7 and FLAIR from UCD_WMH. The subject search had returned about 13,000 scans.
    - They cover 730 of the 937 picked ADNI3/4 sessions; 207, mostly ADNI4, have no IDs in the tables.

- **10 Dec, about 18:20: stage 176 written and built, not submitted** (desktop session; the user asked whether a decoder from the 2 mm contrastive codes could show what a change in a causal-graph variable looks like, then chose "ADNI only").
  - Rules in `causal/stage176/NOTES.md`. The graphs make age and sex the image's parents, so only they get an interventional map; MMSE and NfL get the anatomy they go with; p-tau217 is described.
  - The noise check (`causal/stage176/noise_check.txt`) changed the statistic: the decoded and voxel maps agree at about .80 on the same subjects' pure noise, so they are compared across disjoint halves.
  - `submit.sh` dry run passes; the Run:ai job `burden-s176` (about 2 hours on an A100) waits for the user's OK.
- **10 Dec, about 18:30: stage 176's route amended, before any result.** All 24 working A100s were taken, with 10 of the project's jobs queued for them, while the V100 nodes were taking jobs. Stage 176 needs about 5 GB of GPU memory, so it becomes three per-seed jobs on any GPU type (8 cores, 32 GB), and the last to finish runs the maps (`causal/stage176/NOTES.md`).
- **10 Dec, 18:29: registration re-examined at the user's request; GPU NiftyReg is not repeatable** (desktop session;
  proposal section 0).
  - It ran on this PC, not Run:ai: nipype's record (host `sie114-u-pc`, 18 Dec 2025); T1 19–20 Nov, FLAIR 19–20 Nov
    and 17–18 Dec.
  - The 18 Nov 2025 build detected a Turing card (capability 7.5). The PC now has an RTX 3090.
  - Rebuilt the same commit for the 3090: `~/projects/mri_preproc/niftyreg-build-sm86/reg-apps/`, not installed.
  - The GPU path is not repeatable: 0.6–4.9 mm run to run, and up to 19 mm from the CPU result.
  - The CPU path is repeatable and lands 0.3–2.5 mm from the stored transforms; template mutual information matches
    the stored registrations' to within .001.
  - Recommended (not yet the user's decision): preprocess both visits with the CPU path.
  - The user's IDA export has no image IDs or dates (4 columns); a re-export with them is needed for the 207 sessions.
- **10 Dec, 18:30: stage 176 submitted** (the user: "Yes, submit"). `burden-s176-s42`, `-s1` and `-s2` started at once on V100s; `causal/stage176/wait.sh` is watching.
- **10 Dec, 18:41: download list completed from the user's IDA export** (desktop session; proposal section 0).
  - The export (13,499 series, 845 subjects; Image ID, Study Date, Description) is left at its upload path.
  - `longitudinal_ida_ids.py` (new, this folder) writes `/data/natalia/longitudinal/ida_image_ids_all.txt` (1,690
    IDs, about 77 GB) and `ida_image_ids_added.txt` (the 277 not in the first list).
  - Rule added: a pick must have a T1 and a FLAIR in IDA; else the next session meeting the same rule (13 moved), else
    dropped (97). The group is still decided from every session.
  - Result: 840 of 937 sessions with both views (close 387, progression 74, stable 379).
  - Dropped: 44 ADNI4 visits whose T1 is not in IDA yet (ADNI4 T1s lag the FLAIRs by months), 27 ADNI4 visits with no
    images yet, 23 ADNI3 visits with no series in IDA, 3 missing one view.
  - Repeated scans: every candidate is listed (1 T1 and 9 FLAIR sessions), to be chosen after download.
- **10 Dec, about 19:25: independent review of stages 157 step 4, 173 and 174** (a read-only agent, given the code
  and the rules). It found no coding bug that changes a verdict.
  - Stage 174's rule is flawed: the pooled out-of-fold AUC mixes the folds' scales, which can move ΔAUC by up to
    about .04.
  - Its FreeSurfer comparison was unpaired.
  - Recorded in the stages' notes.
- **10 Dec, 19:29: stage 175 resubmitted on any GPU.** The A100s were full from 17:08, and nothing had run.
- **10 Dec, 19:36: stage 177 submitted** (the triple check, Run:ai CPU; the user: "Yes, build and run").
- **10 Dec, 19:39: the user's download is in** (`/data/natalia/longitudinal/ADNI`, 61 GB, 1,688 of 1,690 image IDs).
  - The 2 missing IDs are table IDs that IDA did not serve. One is a stable ADNI4 T1, with a replacement in the export
    on the same day (to be fetched alone). The other is a close ADNI3 FLAIR with no replacement, so that pick drops:
    839 sessions with both views.
- **10 Dec, 19:53: longitudinal preprocessing started** (desktop session; proposal section 0).
  - The user said "Yes, both": preprocess visit 2 and re-register visit 1 on the CPU.
  - New `longitudinal_preproc.py` (manifest + resumable run). `longitudinal_ida_ids.py` now exposes `final_picks`.
  - Manifest: 838 visit-2 sessions plus 662 subjects' visit 1. One stable T1 waits on image 10864495.
  - Test on 4 subjects: conversion identical to the stored NIfTIs (8 of 8), registration correlates .966–.998 with
    the stored registrations, mask Dice .981–.991.
  - The full run is in the background, about 7 h; outputs and logs are under `/data/natalia/longitudinal/`.
  - The rule for repeated scans was written before any result (proposal).
- **10 Dec, 20:16–20:38: stage 172's seed-166 check, and stages 178 and 179's rules written.**
  - The check (`causal/stage172/NOTES.md`) is described only, from one seed:
    - D80 seed 166 holds 57 of 57 at 40,000 and at 80,000, g09–burden included. The training record's fall after
      40,000 is not a fall in the rules' own-part reads.
    - B80 seed 166 goes from 36 to 54: sulcal from 0 to 14 of 15. It still lacks g09–burden.
  - The user asked whether this reads parcels' features agnostically, then said "let's do both".
    - Stage 178 (`causal/stage178/NOTES.md`; PC, no training, on stage 172's exports) is a label-free map of the
      blocks: own content and exclusive pairs, scored against the factor map. It expects own content in g09
      (ventricle) and one exclusive pair, g09–g10 (burden).
    - Stage 179 (`causal/stage179/NOTES.md`) is stage 166's ADNI rule A166 with D80's settings. It is gated on
      stage 172's L172 for D80 and the user's OK.

- **10 Dec 20:48 (e0), stage 177 crashed; a readout defect.** `burden-s177` failed at 20:24 in V2's FreeSurfer
  reference (a dict-per-subject bug); V1 never ran. V3 shows the defect. Stage 105's kernel readout
  (`panel_check.LooKernel`, unpenalized least squares, then RBF) gives each contrastive code a *lower* R² with both
  views side by side than with either view alone (e.g. 2 mm s42 ST128SV .33 → .04; 1 mm s2 → −.25). The autoencoders
  do not show this. A stand-in simulation reproduces it: the views are closer on training subjects than on new ones,
  and the least-squares stage overweights their differences. Replacing that stage with ridge fixes it and leaves
  single views unchanged. **Suspect until rerun:**
  - stage 154's V (64³ .062, read as "the autoencoder's one scan explains much of the gap");
  - stage 157's described both-scan gap.
  Per-view results are unaffected. Details: `causal/stage177/NOTES.md`. The rerun waits for the user.

- **10 Dec 20:49 (e0), stage 177 amendment A1 written** (K′ ridge-first kernel, sanity check S, V4 recheck of stages 154/157 with a replica gate). Not built or submitted yet.

- **11 Dec 07:50 (e0): stage 175 read (finished 10 Dec 21:11).**
  - At 20 units the models are level. At 64 the autoencoder reads more: +.037 on whole measures, +.061 on own parts.
    Its own parts gain +.069 from the extra width; the contrastive code gains nothing.
  - Through each code's top 20 components, neither model gains from width.
  - The 512-unit rows are withdrawn: stage 105's unpenalized least-squares stage overfits 512 columns (R² as low as
    −1.8). This is stage 177's defect in another form. The 64-unit rows are provisional until re-read with the
    ridge-first readout.

- **11 Dec, about 08:00: stage 176 read** (finished 10 Dec 19:18; results copied back 19:21).
  - G passes in both arms. Sex, MMSE and NfL are shown in both arms (V).
  - D: MMSE level; age, sex and NfL unresolved. A is ahead wherever the seeds are apart, but never by the rule's .05
    in both views (sex in T1: .049). C is never ahead.
  - p-tau217 and NfL track the shared atrophy pattern. Their maps resemble MMSE's and age's, so r_x is well above
    noise even where the code's partial R² is near 0.
  - Corrected the notes' "ceiling c_x": a noise-free map reaches √c_x. No rule used it.
  - `figure.py` draws the 10 map figures and the score chart into `causal/stage176/out/figures/` (with
    `scores.csv`).
  - The background wait loop on the PC never exited (its `pgrep -f` matched itself); stopped 07:47. Nothing
    committed.

- **11 Dec 08:02 (e0): stage 177 A1 submitted** as `burden-s177a1`: K′ for V2/V3, check S, the FreeSurfer reference fixed, V4 (stages 154/157 re-read with a replica gate), then V1. Outputs in `adni/stage177/a1/`.

- **11 Dec 08:10 (desktop): stage 180 rules written** (claimed 08:03; the user: "Yes, write rules").
  - Stage 157's 1 mm autoencoder trained at 64 units (seeds 42, 1, 2). Rule L: does the contrastive code's 1 mm lead
    on lesion load's own part (ST128SV, FLAIR view) survive it? Rule W1: does width help it on FreeSurfer's table?
  - Every code is read at 64 columns, with 20-unit codes padded with noise columns, under the ridge-first kernel K′.
    The reason, found while reading stage 175: a simulation at its split shows the kernel charges about .07–.10 of R²
    for 64 columns against 20, under stage 105's kernel or K′ (`causal/stage180/readout_sim.txt`). So stage 175's W
    understates any gain from width, and a K′ re-read alone would too; D at equal width is unaffected.
  - Seed 42's 1 mm contrastive export is not read, to leave stage 157's confirmation blind. Not built or submitted.
    Details: `causal/stage180/NOTES.md`.
- **11 Dec, 07:50: stage 172 read (`causal/stage172/NOTES.md`; section 8).**
  - R172: the trade was a race.
  - L172: B80 no (0 of 5). It holds 54–56 of 57 and fails only on g09–burden.
  - **D80 yes (5 of 5; 57 of 57 in every run, at 40,000 too), the first parcel arm to pass stage 166's rule.**
  - G172: yes. D172: no difference at 80,000 (median +2; at 40,000, 57 against 36–39).
  - Stage 179's gate is met.
- **11 Dec, 07:53: stage 178 built (`causal/stage178/`).** `run.sh` waits for stage 172's scoring, then runs the toy
  check, then the maps.
- **11 Dec, 08:08: stage 179's ADNI smoke submitted (`burden-s179-smoke`; the user: "sure").** The trainer is stage
  172's with one guard removed, so per-parcel batches run on real banks (amended 08:03, before any run). A fake-bank
  PC check passed, estimating about 30 GiB on a 40 GB A100.

- **11 Dec 08:45 (e0): stage 177 A1 read.** Rule C is **not confirmed**.
  - At 2 mm, the autoencoder given both scans reads WMH better than the contrastive code (−.054). Stage 173's
    per-view lead was the one-scan confound. At 1 mm the contrastive code holds against a both-scan autoencoder
    (+.061, provisional).
  - X′: diagnosis is level. Its one positive cell (CN/AD 1 mm) fails SVM and the held-out test; stage 174's X is
    superseded.
  - V4: replicas exact. Under K′, stage 154's V stands (.069, a lower bound); stage 157's 1 mm both-scan gap −.053 →
    −.001.
  - K′ fixes the side-by-side readout when cross-fitted but not training → new subjects (check S fails in V3).
  - The FreeSurfer WMH reference was not read (a column-key bug).
  - Recorded in the stage 173, 174, 154 and 157 rows and in CLAIMS A4.

- **11 Dec 08:43 (desktop): stage 180 built and submitted** as `burden-s180` (the user: "Yes, build and run").
  - 10 tests pass on stand-ins. K′'s kernel stage reproduces `panel_check.LooKernel` to 1e-8. A smoke run of the whole
    part B on synthetic arrays of the real shapes passes, with the gates refusing it as they should.
  - Pending at 08:45: every Run:ai A100 is in use (dgxa100-b/c/d 8 of 8; dgxa100-a unschedulable). A V100 is too
    small for the 1 mm autoencoder.
  - `wait_s180.sh` is watching (PID 1748060) and reads the rules into `causal/stage180/rules.txt`.
    Details: `causal/stage180/NOTES.md`.

- **11 Dec 09:03 (e0): stage 181 submitted** as `burden-s181`. It re-reads, cross-fitted with K′, stage 154's V (rule V′), stage 157's both-scan gap and stage 175's W and M (with check S_w). Rules in `causal/stage181/NOTES.md` (08:56).
- **11 Dec, 09:04: stage 179's ADNI smoke passed (`causal/stage179/NOTES.md`).** It ran at 0.98 s/step (about
  11–12 hours per 40,000-step seed), with a peak of 33.8 of 40 GB on the A100, and its export worked. The three seeds
  (42, 1, 2) wait for the user's OK.
- **11 Dec, 09:10: stage 179's three ADNI seeds submitted (`burden-s179-s42/s1/s2`; the user: "yes";
  `causal/stage179/NOTES.md`).** These are dense-readout GEO16 parcels on the 2 mm bank, about 11–12 hours each.
  Scoring needs the user's OK. Stage 171's five runs had all finished by then; its `wait.sh` copies, exports and
  scores them.

- **11 Dec, about 09:15: stage 176 triple-checked** (the user: "can you triple check the above"; scripts and outputs
  in `causal/stage176/triple_check/`).
  - Rules G, V and D and every quoted number reproduce from `score.json`, recomputed without `decode.py`.
  - Confirmed: the code path, the covariate order, logged NfL and p-tau217, the same splits in both arms, RAS
    orientation, and no per-subject data on the PC.
  - The √c_x bound holds in all 90 cells and in a simulation.
  - Corrections, no verdict changed:
    - C reads age better in T1 only.
    - The CV fitting loss is about .045 at n = 572, not .035. Every partial R² beats its null, so the codes hold
      about 5–12% of NfL's and p-tau217's residual variance, not "near 0".
    - "Wider sulci", "smaller copies" and "a few per cent" (for sex) are withdrawn. Every map darkens the
      ventricles' rim.
    - Child maps show the anatomy that goes with the change, not what MMSE depends on. The rules' sentence and the
      figure captions are corrected.
    - HANDOFF's claim line no longer says "bootstrap intervals".
  - Untested plain explanations: acquisition is not in W, and age enters linearly.

- **11 Dec, about 10:45: stage 164 amended to option (b); its control's real case rerun** (desktop session; the
  user: "Stage 164 option b first"; `causal/stage164/NOTES.md`).
  - Written before the rerun and before any ADNI result:
    - the real link is .26, the rules' written fallback;
    - the real case passes if no set explains it in at least 8 of 10 draws;
    - on ADNI, "unresolved" is declared as "no set takes the link, but the test cannot confirm it stands beyond all
      of them".
  - Only the real case reruns (`nfl_check.py control-real`). The 8 Dec cell and age draws are kept: `y_real` enters
    only the real case's target, and a new test checks that. 20 tests pass.
  - Running on the PC since 10:39 at `nice -n 5` (10 workers, one thread each; load about 40). `submit_s164.sh` and
    `wait_s164.sh` now read `control_b.json`. The ADNI job `burden-s164` (Run:ai CPU) goes in only if the control
    passes, and only with the user's OK.

- **11 Dec, about 10:55 (desktop): stage 150 read** (`causal/stage150/NOTES.md`). It had sat unread on the cluster
  since 8 Dec.
  - 15 of 18 runs finished. The three 16-unit jobs were deleted early, so 16 units is incomplete. `wait_s150.sh` now
    counts a job Run:ai no longer knows as finished (it would have waited 72 hours).
  - 2 mm reads higher than 3 mm at 32, 64 and 128 units; 512 is unresolved (+1.23). At 2 mm, 512 → 1024 units levels
    off (−0.19).
  - At each width's measured view noise, 2 mm's calibrated width is about 15–16 from 32 to 1024 units (15.12 at
    1024), and 3 mm's levels off at about 14 (14.28 at 512). Stage 127's "about 17" holds only at its calibration's
    lower noise (code audit item 3).
  - A rewording of CLAIMS A1 and HANDOFF finding 9 is proposed to the user. Neither is edited yet.

- **11 Dec, about 11:45 (a desktop session): stage 182 rules written and built, not submitted (`causal/stage182/NOTES.md`).** FastICA on the 2 mm codes, each seed fitted on its own half of the 1,552 subjects and matched across seeds against random rotations. The simulation at the bank's n (synthetic only): the halves design's null is clean (0 of 32 runs), fitting both seeds on the same subjects is not (3 of 16); strong non-Gaussian parts are found at cross-seed R2 .84 (8 of 8) and .75 (6 of 8), not at about .5, and mildly skewed parts never. The Run:ai CPU job (`burden-s182`) waits for the user's OK.

- **11 Dec, 11:56: stage 164's control passes under option (b); `burden-s164` submitted** (Run:ai CPU; the user's
  10:50 OK, "Yes, if it passes"). The real case at .26 was found in 9 of 10 draws, and no set explains it in 10 of 10
  (rule N: "neither" 7, "unresolved" 3). `wait_s164.sh` copies back the aggregates and writes `rules.txt`
  (`causal/stage164/NOTES.md`).

- **11 Dec 11:53 (a desktop session): stage 182 read (`causal/stage182/NOTES.md`).** Submitted 11:50 with the user's OK; ran under 3 minutes. R no split: no component is reproduced by every pair of seeds in both views (T1 none; FLAIR two of three pairs, one each). Gate P: cross-seed R² .74, so the miss is weak evidence against strongly non-Gaussian parts. The autoencoder does not split either (R² .93); the 1 mm pair cannot be read (R² .67). Post-hoc lead: ICA's picks agree slightly above the simulated null, as weak structure spread over many directions. The watcher's new not-found guard first stopped it early on a half-written score; it now needs three answers in a row.

- **11 Dec 12:45 (e0): stage 181 read (finished 09:41).** Check S and S_w pass everywhere.
  - V′ survives. With both scans the autoencoder still misses the contrastive seeds' shared content: 64³ .117,
    16³ .056, 2 mm .082, 1 mm .069 (provisional). Stage 154's "partly" and stage 157's 1 mm −.053 were the readout
    defect.
  - Stage 175 is superseded. Level at 20 units; the wide autoencoder reads more (512 units +.061 whole, +.070 own);
    the contrastive lesion lead (ST128SV own part) is a narrow-code effect.
  - Updated: rows 154, 157, 175, 181 and CLAIMS A3e/A4.

- **11 Dec 11:25 (desktop): stage 180 read** (`causal/stage180/NOTES.md`). It ran 08:56–11:24 on one A100. The
  gates hold: C, the replica exact, readable 190/38.
  - **L: unresolved**, G +.017 [−.072, +.108]. The 64-unit 1 mm autoencoders read ST128SV's FLAIR own part at
    .17/.02/.16; the 20-unit contrastive codes .24/.12; the 20-unit autoencoders about −.02.
    - Width closes .92 [.54, 1.56] of the 20-unit gap; under stage 105's kernel at full width, which leans the other
      way, .72.
    - The wide autoencoder holds it outside its top 20 components.
  - **W1: helps**, whole +.091 and own +.132.
  - So the 1 mm lead at 20 units is mostly width (stage 181's narrow-code effect, at 1 mm). Matched width at 1 mm is
    untested.
  - Described at 2 mm, padded, 64 against 64: the autoencoder is ahead on the table (+.026 whole, +.040 own); the
    contrastive code is ahead on the lesion's own part (+.069, unresolved).

- **11 Dec, about 13:00 (a desktop session): a feature-suppression audit, answered from existing results; no new stage.**
  The user asked whether we can probe the frozen codes for global traits (age, sex, brain volume) against focal ones
  (entorhinal atrophy, deep WMH, MCI conversion), with a masked-image-modelling term as the fix if the focal ones sit
  near chance while the global ones read near 98%.
  - Read from stages 138 (3 mm structures, linear), 144 (2 mm age and sex), 177 (diagnosis AUC, UC Davis WMH) and 181
    (2 mm whole table).
  - Nothing global is near 98%. Age R² is about .5, sex about .45 (0/1 target), ICV about .7.
  - Focal measures read low: entorhinal .13–.15, hippocampus .30–.34. That is about what the image's own 64 components
    read, and well above the untrained floor (about 0).
  - The 14–20-unit autoencoders read the focal measures no better, and diagnosis is level.
  - The one sign is width. At 512 units the autoencoder reads FreeSurfer's table .061 better (stage 181). With both
    scans at 2 mm it also reads WMH better (.28 against .22), because it keeps what only FLAIR shows.
  - Missing: deep WMH (UC Davis gives total WMH only) and MCI conversion (23 converters with 3-year follow-up).
  - Offered: a 2 mm stage with these probes, conversion as a Cox model. Not claimed; waiting for the user.

- **11 Dec 12:56 (e0): stage 185 submitted** as `burden-s185`. Feature suppression or invariance by design at 2 mm: rule U (where the 512-unit autoencoder's lead lies: measures both scans show, or those one scan shows more) and rule Q (does the contrastive spectrum saturate with width), with a replica gate on stage 181's M. Rules in `causal/stage185/NOTES.md` (12:50).

- **11 Dec 13:10 (desktop): stage 184 rules written and built** (`causal/stage184/NOTES.md`, 13:00). Cross-seed
  stability, autoencoder against contrastive: a, the share of one seed's code that another seed's predicts with every
  direction counted once (K′, cross-fitted), and D = contrastive − autoencoder per cell, against a margin from a null
  simulation at each n. Synthetic at 8, 10 and 16 units (same encoder and seeds) on the PC; ADNI at 2 mm (20 units
  ruled; 64 units, 3 mm, 1 mm and narrow-from-wide described) as one CPU job, `burden-s184`, waiting for the user's OK.
  Written knowing stage 141's synthetic partner P and stage 182's ADNI linear cross-seed R² (contrastive .74,
  autoencoder .93). The first null repeats already show the point: with three seeds per arm, D moves by up to about
  .02 when both arms are drawn the same way, and the subject-resampling interval often excludes 0, so the margin
  comes from the simulation.

- **11 Dec about 13:45 (desktop): the contrastive training logs read**, after the user said "fundamentally i think
  something is wrong with the training". No stage. Sources: stage 131's and stage 157's logs on the PC, stage 150's
  in the cluster's `adni/logs/`; `warm.py`'s TailCode.
  - **The seed spread is real.**
    - Per measure, K′ R² varies about twice as much across contrastive seeds as across autoencoder seeds: SD
      .015–.025 against .007–.017 (stage 180's readings, 2 and 1 mm, 20 and 64 units).
    - The contrastive seeds rank the measures less alike (r .93–.98 against .98–.99).
    - Each seed's mean is level with the others'.
  - **InfoNCE saturates early.** By 4,000–8,000 of the 20,000 steps, at every width and both resolutions, the
    training loss is .04–.11, and about .015 at the end (chance is log 32 = 3.5).
    - After that, the cross-view prediction term rises at 20 and 64 units (.30 → .34–.38). It falls only at 512 units.
  - **The code keeps changing anyway.**
    - Its effective rank climbs to the end: at 64 units from about 10 at 10k steps to 22–29 at 20k; at 512 units from
      12 to 25–31. At 20 units it ends at 6 in one seed and 10–11 in the others.
    - Evaluations with the running gauge swing by up to .5 between checkpoints. With the recomputed gauge, which the
      exports use, they hold at .95–.98.
  - **Design notes.**
    - A batch is an anchor's 31 nearest neighbours in the current code, rebuilt every 500 steps.
    - The pooled features are standardized by that batch's own statistics before the head (BatchNorm,
      `--gauge batch`), so the loss sees only differences within a neighbourhood. Exports use population
      statistics. TailCode's `--gauge running` exists for this mismatch; the recipe does not use it.
  - **Reading** (post hoc): after about 8,000 steps neither loss improves at 20 or 64 units, yet the code keeps
    moving. Each seed's code is wherever it had drifted at 20,000 steps. That fits both the low seed agreement and the
    wide codes' smaller gain from width. No code defect was found.

- **11 Dec 13:09 (e0): stage 185 read (finished 13:08).** Replica exact.
  - U reads suppression: the wide autoencoder's lead is on measures both scans show (+.062, 144 measures).
  - Q is mixed. The contrastive code's spectrum is wider than the autoencoder's at every width, so this is not
    collapse.
  - The leads concentrate on the posterior fossa (cerebellar cortex, brainstem, fourth ventricle) at the field edge.
    Augmentation invariance (6 mm jitter) or under-training at width are untested plain alternatives to InfoNCE
    suppression.

- **11 Dec 13:16 (e0): stages 186 and 187 claimed, rules written (13:15).** Stage 187's six A100 training jobs submitted: 64 units without shifts or rotations, and the 512-unit runs continued 20,000 steps; three seeds each.

- **11 Dec 13:32 (e0): stage 186 submitted** as `burden-s186`. From the atlas alone, training's shifts and rotations cannot carry the posterior fossa out of the 96³ box: only the frontal poles are exposed, so rule E is not read. Amendment A2 (13:20, before any D) adds rule E2: is the deficit where TailCode's tails cannot look (cells under 90% brain occupancy)? Stage 187's rule J moved to the whole table (its A1).

- **11 Dec 13:43 (e0): stage 186 read (finished 13:42).** Replica exact.
  - E is not read, and the box edge cannot carry the posterior fossa out of view. E2: TailCode's pooling is not it.
  - Two separate effects.
    - A contrastive blind spot on the posterior fossa at every width: cerebellar cortex +.22/+.21 already at 20
      units, where the rest is level.
    - A general width effect on everything else (+.008 → +.061).
  - Untested plain explanation for the blind spot: posterior-fossa content differs between each subject's two scans
    (FLAIR coverage or artifacts, skull-strip level), so the objective treats it as view-specific.

- **11 Dec, 12:01: stage 164 on ADNI reads "unresolved".** AE20's NfL link (.057) is not scanner (ACQX r 1.14) and
  not age (r 1.08). Scan-quality and mask measures take about half (QC r .54, just above the .5 cut; with QC ~.03,
  p .06–.16). T1 and FLAIR carry it alike; C20 shows none. Details in `causal/stage164/NOTES.md`.

- **11 Dec, about 15:50 (desktop): stage 183 rules written and built, not submitted (`causal/stage183/NOTES.md`).**
  - The question: where the 2 mm 20-unit contrastive network loses small features' own parts (stage 158's k = 1),
    to tell the user's two explanations apart. Suppression would show as the trained backbone holding less than its
    untrained twin; width as the code dropping what its backbone holds, and a 64-unit code recovering it.
  - Targets, each read in its home crop: VENT, MTL, DGM, WMH, THICK, hippocampal and ventricular asymmetry, and the
    posterior fossa (PF, added 15:48 after reading stages 185–186's rows; before any result).
  - The simulation at n = 1,019 (synthetic) set m = .05: the paired null's sd is .02, a loss of about .09 is detected
    92–96% of the time, and a 64-column source reads .02–.03 below a 20-column one at the same signal.
  - 17 tests pass, including the real 2 mm architecture end to end on a fake bank; its codes reproduce
    `adni_width.export`'s exactly.
  - The dry run passes. The cluster's `warm.py` differs from the PC's only in training additions.
  - The Run:ai CPU job `burden-s183` (export, then score; about an hour) waits for the user's OK.

- **11 Dec, about 16:00 (a desktop session): stage 188 rules written and built, not submitted (`causal/stage188/NOTES.md`).** The user asked whether a training set-up problem, maybe feature suppression, makes the contrastive seeds disagree. From existing results: a kernel readout leaves the seeds apart (stage 144), training subjects are told apart better than new ones on the training-time gauge (stage 131's logs), and S16 found memorisation, not too few negatives, behind lost parts on a fixed set. Stage 188 splits each seed's code into the part the other seeds predict and its own part, and asks whether the own part agrees between the views among training subjects only. The Run:ai CPU job (`burden-s188`) waits for the user's OK.
- **11 Dec, 17:45: stage 171 read (`causal/stage171/NOTES.md`; section 8).**
  - **Untied backbones pass too (5 of 5 at 40,000, 53–55 of 57); untying adds (median +16 over B80 at 40,000).**
  - g09's burden is held with the averaged readout kept (share .73–.84).
  - So B's failure was the shared backbone combined with averaging. Either fix works: a position-keeping readout
    (stage 172's D80, 57 of 57) or a backbone per parcel.
- **11 Dec, evening: longitudinal preprocessing done (proposal section 0).**
  - All 3,010 manifest rows went through every stage except one visit-2 session (registration found no overlap: the head
    is about 21 cm off-centre in the header).
  - `longitudinal_preproc.py select`: bank exclusion rule on every pair; visit 1 645/662 kept, visit 2 809/838.
  - 797 sessions / 635 subjects usable with both visits (close 363, progression 69, stable 365).
  - Image 10864495 is still to download.

- **11 Dec 17:45 (desktop): stage 184 part A read; part B submitted 17:43** (`burden-s184`, with the user's OK).
  The null simulation puts both margins at the .03 floor. Synthetic, rule S: contrastive more stable at 8, 10 and
  16 units (D in a: +.065, +.091, +.150; the expectation said level at 8 and 16). P, the variance-weighted share
  stage 141 used, is nearly level (+.02, +.02, +.01) and replicates stage 141 to .001. The autoencoder's seeds agree
  on its strong directions and differ on its weak ones; at 16 units its last four directions hold 0.3% of its
  variance (described after the reading). What its seeds share includes each view's style (.10–.17 of the code).

- **11 Dec 17:52 (e0): stage 188 submitted** as `burden-s188` (CPU), a desktop session's built stage, after the user said "ok run 188" in e0. The files were unchanged and checked against their recorded hashes. Its own `wait_s188.sh` is watching (PID 2509170) and writes `causal/stage188/rules.txt`.

- **11 Dec 17:55 (desktop): stage 184 part B read** (job `burden-s184` 17:43–17:48). ADNI, rule S at 2 mm and 20
  units: autoencoder more stable, D −.164 (a .72 against .89; margin .03). 3 mm (−.15), 1 mm (−.25) and 64 units
  (−.31) agree. Not the readout, the weighting or width: the 20-unit contrastive codes are predicted equally by
  another 20-unit seed (.72), a 64-unit contrastive code (.73) or a 64-unit autoencoder (.74). The contrastive seeds
  share about 17 of 20 directions loosely and only 5 almost exactly (autoencoder 19 and 15.5). Synthetic, with
  encoder and seeds matched, goes the other way. Post hoc, for A3e: with a 64-unit autoencoder as predictor, stage
  181's 2 mm gap is +.02 (+.133 with the 20-unit one); CLAIMS.md not edited. The moves, training length and
  memorisation explanations are stages 186–188's.

- **11 Dec 17:55 (e0): stage 188 read (17:54).** Rule M reads memorised in all three 2 mm contrastive seeds.
  - The part of each seed's code that other seeds do not predict agrees between a subject's T1 and FLAIR among
    training subjects (.57–.72) but hardly among new ones (.13–.23). The drops are +.45 to +.49, against d* .027.
  - Gate A passes. The whole contrastive code also drops (.96 → .81); the autoencoder's does not. 1 mm is memorised
    too.
  - The leading explanation for the contrastive symptoms is now memorisation of the 1,121 training subjects:
    the seeds disagreeing, little gain from width, variance spread without anatomy.

- **11 Dec 18:15 (desktop): why the 2 mm contrastive seeds disagree** (recorded in `causal/stage184/NOTES.md`).
  Stage 188's memorisation shows in the training logs too: at step 20,000 the training InfoNCE loss is .02 (seeds 42,
  1, 2) on nearest-neighbour batches; cross-view top-1 is .88–1.00 among training subjects against .65–.93 among new
  ones. Synthetic, same recipe, ends at .23. Seed 42's exported code sits at a dip (new-subject top-1 .875 → .645 in
  the last 4,000 steps; `warm.py` keeps the last step, the autoencoders their best validation weights). Untested:
  whether code batches drive it on ADNI (their win over uniform batches is a synthetic result).

- **11 Dec 18:15 (desktop): stage 189 drafted, not submitted.** Stage 131's 2 mm 20-unit contrastive recipe retrained
  with uniform batches (`--uniform` in place of `--code-batches 500 --code-neighbours 31`), seeds 42, 1, 2, plus one
  code-batch replica of seed 42. Rule B: does the own-part drop (stage 188's memorisation) fall by .08 or more, to at
  most half of the code-batch arm's? Rule S: does cross-seed a (stage 184's) rise by .03 or more? Gate G recomputes
  the code-batch arm's drops against stage 188's. Rules, code, tests and a dry run in `causal/stage189/`; four A100
  jobs (`burden-s189-*`) and one CPU scoring job wait for the user's OK.

- **11 Dec 18:14 (desktop): stage 189's four A100 jobs submitted with the user's OK ("Yes, submit").**
  - Jobs: `burden-s189-uniform-s{42,1,2}`, `burden-s189-replica-s42`. All pending, behind stage 179's three running
    jobs and stage 187's six jobs (three running, three pending).
  - `causal/stage189/wait_s189.sh` is watching (PID in `wait.pid`). Once the training jobs finish, it submits the CPU
    scoring job `burden-s189-score`, copies back the aggregates and reads rules B and S.
- 11 Dec 19:50 stage 178: runner stuck 09:11-19:50 on a self-match in its heavy-scoring wait (its launching shell's command line held the pattern); relaunched detached, run.sh unchanged; nothing had been scored.
- 11 Dec 20:11 stage 179: 3 ADNI seeds done at 40k, exports on cluster, aggregates copied back; scoring job awaits the user's OK.
- 11 Dec 20:14 stage 179: scoring job burden-s179-score submitted 20:12 with the user's OK (dry run first; region_adni.py check amended, see NOTES); wait_score.sh watching.
- 11 Dec 20:55 stage 178: toy check FAILS 0/5 (finds b09 own and the b09-b10 pair every seed, but adds spurious own b10 x3 / pairs x2); nothing mapped; amend or close is the user's call.
- 11 Dec 21:14 stage 178: diagnosis on toy seed 179: the count fails because the counted directions are not factors; the amount version (own share, drop-one pair share) gives b09 own .39 vs b10 .09 vs the rest -.05, and pair b09-b10 .039 vs the others <= .006. Exploratory; any amendment is checked on fresh seeds.
- 11 Dec 21:18 stage 178: amendment A1 written (amounts not counts; own share >= .20, pair >= .02; fresh toy seeds 190-194 at n=1,000 (decides) and n=431 (ADNI size); D80 maps only if n=1,000 passes).
- 11 Dec 21:33 stage 178 A1: block_amounts.py and run_amounts.sh built and code-tested (smoke on seed 999 and the 200-step export; not results); run_amounts.sh launched 21:32 (toy A n=1,000 -> toy B n=431 -> D80 maps only if A passes).
- 11 Dec 22:26 stage 178 A1: toy check A PASSES 4/5 (pair b09-b10 found 5/5 at .08-.17 vs others <= .008; own b09 4/5, missed in seed 192 at .113 < .20; no false hit above .033). Toy B (n=431) running; D80 maps follow.
- 11 Dec 22:42 stage 178 A1: toy check B (n=431) PASSES 5/5 (own b09 .27-.43; b10 rises to <= .144; pair b09-b10 .08-.17 vs others <= .012). The measure may be used on ADNI's held-out subjects in a later stage with its own rules. D80 maps running.
- 11 Dec 23:48 stage 178 A1: D80 maps (seeds 166-170) read: O178 YES 5/5 (g09 own share .25-.27, others <= .013); X178 UNRESOLVED 2/5 (pair g09-g10 .005-.039 vs line .02; in seeds 168-169 no larger than unshared pairs); N178 YES 5/5 (own part ventricle .34-.43, pair parts burden .47-.57; named in place, the map found the pair in 2 runs). Described maps (D80 40k, B80) running to ~01:50.
- 12 Dec 00:51 stage 179: scoring done 00:40, aggregates copied back (no subject IDs). A179 NO DIFFERENT: 7 entries (5 GLOBAL, 2 VENT), median gain +.028 (line .05), 6 of 7 gaining; g02 VENT components better (-.05). Untrained blocks read nothing; blocks carry less scanner than components. Stage 178's count map on these blocks not read (that count failed its toy).
- 12 Dec 01:35 stage 178 A1: described maps done 01:34 (rules unchanged). B80: g09 own .29-.50, NO g09-g10 pair (<= .002), as expected; D80's pair (.005-.039) is above B80's in all 5 runs but matches g05/g07-g09 sharing (<= .008) within runs. D80 at 40k: own .19-.23 (s170 .189 under the line), pair .006-.021. Stage 178 finished.
- 12 Dec 09:18 (e0): status check. Stage 187's six A100 runs finished (64 units without moves 11 Dec 19:34–21:37; 512 units at 40,000 steps 12 Dec 02:14–03:01); exports on the cluster, not scored, scoring code still to write. Stage 157's seed 42 trained on CREATE (job 39205266, to 11 Dec 20:49); its export is on Run:ai (20:59, sha256 c7ad31f66026), so step 4's three-seed rerun can run; spare links 39205267/39205268 still queued. Stage 189: three of four runs done, uniform-s42 at step 18,350 of 20,000 at 09:11. Stage 183's job still waits for the user's OK.
- 12 Dec 09:33 stage 190: rules written (causal/stage190/NOTES.md) before any code: 1 mm vs 2 mm voxel components of the 16 GEO16 regions on stage 179's targets (R190: >= 2 new regional pairs at .10, or median gain >= .05 with 2/3 gaining). The user chose 'Check only, decide later' (OK to submit the one CPU job). Gate for 1 mm parcel training.
- 12 Dec 09:34 (e0): the user said "Yes" to scoring stage 187 (with stage 188's measure added, amendment A2 at 09:27),
  submitting stage 157's three-seed rerun and cancelling seed 42's spare CREATE links. Links 39205267/39205268 were
  cancelled at 09:21. Stage 187's scoring (`retrain.py`, 10 tests, smoke) and stage 157's rerun (`*_s157e.sh`, output
  `step4_3seeds`) are built and their dry runs pass, but nothing can be submitted: Run:ai's token on aicheadnode expired
  between 09:15 and 09:26. Stage 189's watcher will fail to submit its own scoring job too if the login is not renewed
  by about 09:45.
- 12 Dec 09:42 stage 191: rules written (causal/stage191/NOTES.md) before any code: does SynthSeg agree with FreeSurfer on each structure's region-specific part (22 matched volumes + 2 asymmetries; R191 per group r² >= .25 real, < .10 mostly tool-specific; VENT control >= .25). The user asked for this check before stage 190's 1 mm job, which waits (its stand-in test is being fixed).
- 12 Dec 09:43 stage 191 amended before code: ASYM leaves R191 (its region-specific part is ~0 by construction: both inputs are MTL/VENT columns); R191 reads MTL and DGM with VENT the control. Same note added to stage 179 (A179's ASYM blanks say nothing about the images) and stage 190 (ASYM cannot contribute to (a)).
- 12 Dec 09:47 stage 191 built and stand-in tested (TEST SCORE191 PASSES: control .97, MTL real .98, DGM tool-specific .00 by construction). Dry run next.
- 12 Dec 09:49 stage 191 dry run: all checks pass except Run:ai login (token expired on aicheadnode); nothing submitted; waiting for the user's runai login.
- 12 Dec 09:58 stage 190 built and stand-in tested (TEST SCORE190 PASSES: alignment guard works, verdicts at thresholds). Waits for stage 191's result and the Run:ai login.
- 12 Dec 12:57 stage 191 submitted after the user's runai login ("okay run"): all checks passed, score191.py (6dc341b06fb6) and job_s191.sh (b4ec0be2210d) copied with checksums, burden-s191 running (CPU 8-16, 32-64 GB); wait_s191.sh watching. Stage 190 waits for its result.
- 12 Dec 12:59 stage 190 dry run: every check passes (read-only; nothing copied or submitted). Its submission waits for stage 191's result.
- 12 Dec 13:01 (e0): the user renewed the Run:ai login. Stage 157's three-seed rerun of step 4 was submitted at 12:59
  (`burden-s157-step4r` and `burden-s157-step4rd`, both running; `wait_s157e.sh` watching). Stage 187's scoring was
  submitted at 13:00 (`burden-s187-score`, running; `wait_s187_score.sh` watching). Both scripts passed all their
  checks again first. Stage 189: all four runs finished (uniform-s42 at 09:46). Its watcher could not submit
  `burden-s189-score` because the token had expired, and it exited at 09:46. Its scoring is not submitted; that is
  for its owner or the user to decide.
- 12 Dec 13:10 stage 191 read (ran 12:57-12:59, 739 subjects, median Dice .887): R191 control passes (VENT .71); MTL real (.32; hippocampus .71/.74, amygdala .46/.51, entorhinal/parahippocampal .07-.17); DGM real (.51). Stage 179's MTL/DGM blanks are anatomy a second tool measures, which the 2 mm codes miss. Results: causal/stage191/score.json (f782968e277d), rules.txt (0e2629bd8306); no subject IDs.
- 12 Dec 13:10 stage 190 submitted (burden-s190, CPU 16-32, 64-128 GB; score190.py d8de6a371ca8, job_s190.sh 5bff24b33ed7), under the user's "Check only, decide later" OK, after stage 191 as the user asked; wait_s190.sh watching. No 1 mm trainer work until the user decides.
- 12 Dec 13:25 (e0): stage 187 read (scored 13:19; replica holds). J THE MOVES HELP: the 64-unit code without
  shifts and rotations reads less (Δ −.085 [−.095, −.074]) and memorises almost completely (training top-1 1.000,
  validation .11–.17). L LONGER TRAINING COSTS ANATOMY: 20,000 more steps at 512 units after a warm restart give ΔL
  −.040 [−.047, −.035] (held-out subjects alone −.024) while validation top-1 holds. Both 11 Dec expectations were
  wrong. A2's memorisation expectation held in every seed (own-part drops B1 +.74–.75 against c64 +.57–.60; B2 +.88
  against c512 +.54–.62). Neither of stage 185's plain alternatives explains the autoencoders' lead (D64 +.110, D512
  +.101); the plain reading is overfitting at n = 710, as stage 188 predicts.
- 12 Dec 13:35 stage 190: the first submission (burden-s190) stopped on its alignment check (T1 r .90-.92, FLAIR .84-.89; best one-voxel shift .957/.94; seven tries). Cause: adni_bank.py centres the 2 mm and 1 mm boxes 1 mm apart on the two 181-voxel axes (offsets -1, 0, -1, confirmed with the builder's own functions), and averages brain voxels only. Amendment A1 (before any read): 1 mm regions and the alignment check on the builder's grid; R190 unchanged. Old version kept in causal/stage190/v1/.
- 12 Dec 13:57 stage 190 amendment A1 built and stand-in tested (TEST SCORE190 PASSES: offsets -1, 0, -1 as adni_bank.py gives; alignment r 1.0000 on the corrected grid against .97 shifted, .94-.95 old grid; guard works); dry run passes; resubmitted as burden-s190b (score190.py b606ae63b9db, job_s190.sh 51f647d2655c; log stage190b.log); the first version's files moved to stage190/v1/ on the cluster, nothing deleted; wait_s190.sh watching.
- 12 Dec 15:20 stage 190 read (burden-s190b ran 13:57-15:12; alignment r 1.0000 on A1's grid, old grid .83-.92): R190 1 mm does not help. (a) No MTL/THICK/DGM/WMH/ASYM pair reaches .10 at 1 mm (best .02-.04). (b) 2 VENT entries (.18 at both sizes), median gain -.004, 0 of 2 gaining. Every read within about .01 of 2 mm; scanner the same. Results: causal/stage190/score.json (355b8d8ddeb2), rules.txt (f499b2403627), logs/stage190b.log (3e3967f64d6d); no subject IDs. No 1 mm trainer work; the user decides.
- 12 Dec 16:43 (e0): stage 157 step 4 read with all three seeds; this is the stage's reading (core 12:59–14:18,
  described to 16:40; replicas exact). T1 unresolved, K1 keeps, G1 LEVEL (ΔG −.006 [−.018, +.007]; provisional
  unresolved), J1 partly, O1 no difference, D partly, N views differ (T1 now weakly named by anatomy; provisional
  unnamed). The 1 mm WMH lead shrinks to +.080 in T1 (not apart) and +.096 in FLAIR (apart), from +.11 in both. Step
  4's both-scan gap reran the defective readout; stage 181's cross-fitted reading stays the reference.
- 12 Dec 18:33 (e0): stage 189's scoring submitted at 18:31 with the user's OK. The four training runs had finished by
  09:46, but the watcher's submit failed then (expired Run:ai login). It was restarted after checking that the
  cluster's five files still match (sha256) and that the four exports exist. `burden-s189-score` is running, and
  `wait_s189.sh` (PID 3193561) will read the rules. Recorded in causal/stage189/NOTES.md, including that e0 read the
  runs' step-20,000 evaluation lines at 14:55; they are described only and the rules are unchanged.
- 12 Dec 18:36 (e0): stage 189 read (scored 18:31–18:34; gates G and T pass). B NOT THE CODE BATCHES: Δ_B +.062
  against a .08 margin. Every uniform seed memorises slightly less (own-part drops .36–.42 against .45–.49), but
  within the margin, and rule M on uniform alone says memorised. S NO DIFFERENCE BEYOND SEED NOISE (D_U −.002 [−.008,
  +.002]). Both expectations were wrong. The code-batch replica reproduces stage 131's seed 42 exactly (a 1.000, the
  same log line): training is deterministic per seed. With stage 187: the memorising follows from about 570 passes
  over 1,121 subjects; the moves limit it, more steps add to it, and the batch rule does not matter. Correction to the
  13:25 entry: the contrastive models trained on 1,121 subjects, not 710 (710 is the readout's training set); stage
  187's notes and HANDOFF row are corrected.
- 12 Dec 22:09 (e0): the user chose two follow-ups ("Let's do 1 and 2"). Stage 192 reruns stages 177 and 181's scorers unchanged now that stage 157 has exported a third 1 mm contrastive seed (42); it settles the two provisional 1 mm numbers in CLAIMS A4 (WMH +.061) and A3e (gap .069) by those stages' own rules (C1, G1), with every non-1 mm number as a replica gate. Stage 193 reads anatomy and memorisation at every 2,000 steps from stage 189's saved checkpoints (no training; rule F: does anatomy fall after its peak, the peak picked on training subjects and judged on held-out ones). Rules in causal/stage192/NOTES.md and causal/stage193/NOTES.md, written before any code or result. Correction to the 19:39 report to the user: CLAIMS A4 does wait on stage 157's third seed (it says so since 11 Dec); e0 had said nothing in CLAIMS did.
- 12 Dec 22:11 stage 194 rules written (causal/stage194/NOTES.md), before any code or result. The user asked what fundamentally formed the synthetic-vs-ADNI difference and agreed to the proposed test ("Ok let's do that"). Synthetic main bank, stage 145's crop readout unchanged; arms S1 (temporal and thickness amplitudes x1/32, ADNI-sized), S2 (generator's nuisance fields on), S3 (both); R194: does an arm bring temporal and thickness own parts below .10, as on ADNI. PC only, no ADNI data. (Stages 192 and 193 were taken by another session at 22:09.)
- 12 Dec 22:23 (e0): stages 192 and 193 built and submitted with the user's OK. Stage 192 (`burden-s192`, CPU, 22:16): `read192.py`'s 9 tests pass on stages 177 and 181's own reports; watcher PID 3297646. Stage 193 (four A100 export jobs, 22:23): `curve.py`'s 10 tests pass; watcher PID 3301201 submits the scoring job when the exports are done. Both dry runs' checks passed (cluster code matches the PC's; every input there).
- 12 Dec 23:12 stage 194: amendment A1 (22:39, before any full-size build or read): each arm is read on its own 1,000 test subjects; the 990-common-subjects requirement is withdrawn, because the stand-in redrew 1 of 32 subjects under the nuisance fields (lesion no longer fits) and R194 compares each arm with a fixed line. Built and stand-in tested (TEST SCORE194 PASSES: hooks reach the renderer; S0 stand-in equals the stored main bank's first rows; scorer end to end). build194.py fd171fe8be47, score194.py 7db9b82d7f84. The seven full-size banks are building in the session scratchpad; scoring follows.
- 12 Dec 23:15 (e0): stage 193 read (exports 22:23–22:42, scored 22:42–23:13; gates T, E, A, G pass, every replica exact). F LEVEL by the letter: the anatomy peak on training subjects is at step 20,000, so Δ_F = 0. The rules' reading is (3), still rising, on a near-tie (18,000 trails by .00004; with it the reading would be (2), level while memorisation grows). Rule M: memorised from step 4,000; own-part drops grow from .02–.06 to .36–.42. Anatomy is level to 10,000, then rises (held-out +.018 [+.003, +.033] whole, +.027 [+.013, +.041] own parts from 2,000 to 20,000). At 20 units memorising does not cost anatomy within 20,000 steps; stopping early would not help. Stage 187's cost was at 512 units and 20,000 → 40,000 steps, so width or later training remains open.
- 12 Dec 23:20 (e0): stage 192 read (ran 22:16–23:17; gates pass, every replica exact). C1 NOT CONFIRMED: with three 1 mm contrastive seeds, the WMH lead over an autoencoder given both scans is +.022 [−.017, +.069] (two seeds +.061); per view the lead remains, so at 1 mm too it is the one-scan confound. G1 PARTLY: the 1 mm both-scan gap is .062 [.058, .069], just under half its same-view .131 (two seeds .069 survived). Rows 157, 173, 177 and 181 note the three-seed values. CLAIMS A4 (the 1 mm exception goes) and A3e (1 mm .062, partly) need rewording; proposed to the user, not edited.
- 12 Dec 23:38 stage 194 read (seven synthetic banks built 22:41-23:32 in the session scratchpad, scored 23:34-23:37; S0 = stored main bank exactly and reproduces stage 145's factor map to .0000): R194 effect size alone suffices. S1 (temporal and thickness edges ~0.1 voxel): own parts temporal -.00, thickness -.00 (ADNI .04, .01); V and L unchanged. S2 (generator's nuisance, K=1): temporal .29, thickness .05 (no match); S3 matches. Sweep: temporal .68/.25/-.01/-.00 at 3.8/0.94/0.24/0.12 voxels; thickness gone by 0.47. K=3 (described): temporal and thickness gone, burden .06. Results: causal/stage194/score.json (4f09dff15a22), rules.txt (ee2068563242). The banks (~22 GB) stay in the scratchpad until the user says otherwise.
- 13 Dec 00:11 stage 195 rules written (causal/stage195/NOTES.md), before any code or result. The user asked whether anything else could be done after stage 194 and agreed to the proposed route ("Yeah"): read the synthetic factors from the stretch maps of a nonlinear warp to a common template (NiftyReg reg_f3d, log Jacobian; tensor-based morphometry), with stage 145's crop readout, on stage 194's banks. R195: in S1 (ADNI-sized), do temporal and thickness own parts reach .10 from the stretch maps? PC only, no ADNI data.
- 13 Dec 00:17 (e0): the user chose two remedies for memorisation ("Let's write and run stage 1 and 2"). Stage 196 (194 and 195 were taken by desktop sessions tonight; section 2's next-free line now says 197): stage 131's 2 mm 20-unit recipe retrained with stronger shifts and rotations (M) and with a softer InfoNCE (T, temperature 0.3), three seeds each, against stage 131's codes. Rules B (memorisation), S (seed agreement) and A (anatomy) reuse stages 189 and 187's margins. Rules in causal/stage196/NOTES.md, written before any code or run.
- 13 Dec 00:23 (e0): stage 196 built (10 tests pass; dry run passes) and its six A100 training jobs submitted with the user's OK; watcher PID 3358516 submits the scoring job when they end (about 6–9 h per run).
- 13 Dec 00:24 stage 197 claimed (section 2's next-free line now says 198) and its rules written (causal/stage197/NOTES.md), before any code and before stage 195's result. The user: "If this works run the ADNI run too without my okay". It runs only if R195 reads "recover" or "partly": NiftyReg stretch maps of the 2 mm T1 bank (template from 200 training subjects), stage 156's anatomical crops and step A readout; R197: do MT-MTL and DG-DGM unique parts read at least .05 above the T1 intensities (.08, .14)? One CPU job; per-subject maps stay on the cluster. Stage 195: amendment A1 (00:19, before any factor read): scans blurred (sigma 1 voxel) before registration, after calibration on known stretches showed the phantom's hard edges hide small stretches.
- 13 Dec 00:41 stage 195: amendment A2 (00:40, before any factor read or full-size map): NiftyReg's affine reg_aladin now runs before reg_f3d. In the stand-in, about 15% of the default warps diverged (warped scan against the template r = -.64 to .53) and folded; with the affine step none of 8 test scans folded (r .87-.99). The stretch map is the log of the full Jacobian determinant, floored at .05 and counted (check: under 0.1% of brain voxels). Stage 197's A1 does the same for ADNI. The registration workers are launched with taskset on the parent's CPU set, because forked workers were found pinned to CPUs 0 and 8 (cause unknown; results unaffected). Both stand-in tests are rerunning.
- 13 Dec 00:56 stage 195 built and stand-in tested (TEST STRETCH195 PASSES: known stretches through affine + nonlinear read within .006 of the truth; at most 0.03% of brain voxels floored); full run started on the PC (template, then five arms' maps, then scoring; about an hour). Stage 197 built and stand-in tested 00:53 (TEST SCORE197 PASSES); it waits for R195.
- 13 Dec 04:43 stage 195 read (ran 00:56-04:42 on the PC): R195 they do not. In S1 (temporal and thickness edges about 0.1 voxel) the warp stretch maps read both own parts at .00, as the intensities did in stage 194. Checks passed: brain size .91 raw from C, folds at most 0.097% of brain voxels, warped scans .99 against the template. Stretch maps beat intensities on thickness at full size (.46 vs .29) and at A = 1/4 (.11 vs -.03), and on ventricle (.51 vs .30); below a quarter voxel neither reads anything. Results: causal/stage195/score.json (62477ca86f7f), rules.txt (71a67b4258a8). Stage 197 (ADNI) not run: the user's advance OK was conditional on stage 195 working; nothing was copied or submitted.
- 13 Dec 08:24 stage 198 claimed (next free now 199) and its rules written (causal/stage198/NOTES.md), before any code or result: label-free tissue counts per crop on ADNI (a three-class Gaussian mixture of each 2 mm T1 scan's brain intensities, posteriors summed inside stage 156's anatomical crops); R198: do the counts read MT-MTL and DG-DGM unique parts at least .05 above the T1 intensity components (.08, .14)? Stage 197 amendment A2: it runs after all, with the user's OK ("Ok" to running both checks), because the phantom erases partial volume, so stage 195's negative does not settle real scans. Both are CPU jobs on the cluster; per-subject data stays there.
- 13 Dec 08:34 stage 197: submitted 08:25 as burden-s197; it stopped at its first affine registration (exit 127: reg_aladin had not been copied when A1 added it; the PC's reg_aladin also links libcuda, absent on CPU nodes). A3 08:31: NiftyReg 1.5.78 rebuilt CPU-only from a copy of the same source (affine, warp, warped image and Jacobian bit-identical to the PC binaries on a test pair); resubmitted 08:33 as burden-s197b (stage197/binb, job_s197b.sh, adni/stage197b/, log stage197b.log), running; the failed burden-s197 keeps retrying and failing without touching 197b's files. Stage 198: A1 08:33 (mixture started by k-means, 5 starts, after the stand-in showed percentile starts mislabel classes when one tissue dominates); its stand-in test is rerunning.
- 13 Dec 08:40 stage 198 built and stand-in tested 08:39 (TEST SCORE198 PASSES: tissue counts match known voxel counts on a made-up scan; end to end on 112 fake subjects); dry run passes; submitted as burden-s198 (CPU 16 cores, 32-64 GB; score198.py f0b73d2eca98, job_s198.sh 2d06d60d3a38); wait_s198.sh watching. Stage 197b running since 08:33.
- 13 Dec 10:29 stages 197 and 198 read. Both jobs had computed and written score.json and rules.txt (197b at 10:07, 198 at 10:21) but exited with status 1 straight after: score197.py and score198.py's main() return the rules text, which sys.exit() prints as an error. Run:ai retried each pod (197b three times, 198 five), every retry overwriting the log, and the watchers (waiting for DONE) copied nothing. Copied back by hand 10:27 with the watchers' checks (no subject ID, files unchanged during the copy, JSON parses). **R197: the stretch maps read more of this anatomy:** MT-MTL .17 against T1 intensities .08, DG-DGM .39 against .14 (segmenters .32 and .51). **R198: it does not:** counts -.00 and -.00. Lead outside the rules: stretch maps read WMH's unique part at .52-.53 from V and PV. Readings in causal/stage197/NOTES.md and causal/stage198/NOTES.md.
- 13 Dec 11:57 stage 196 read (multiview-crl-e0). Training ended 11:36 (M seed 2 on a slow node), scored 11:39–11:51. Gates G, A, T pass (C's replicas exact). **M, stronger moves (6 voxels, 6°): no effect** (Δ_B +.070, margin .08; D +.007; anatomy level, −.008). **T, softer InfoNCE (0.3): costs anatomy** (Δ_B +.035; seeds agree more, D +.071 [+.064, +.079]; anatomy −.0303 [−.037, −.023], a hair past −.03). Neither remedy fights memorisation by the rules; expectations wrong for both. Reading in causal/stage196/NOTES.md.
- 13 Dec 17:32 stage 199 claimed (next free now 200; desktop session): a supervised upper bound on ADNI. Stage 131's 2 mm encoder (T1 view, 20-unit code) trained with labels on FreeSurfer's MTL, DGM and VENT own parts, cross-fitted over stage 156's 1,019 subjects, against the T1 crop components (.08, .14). Rules go in causal/stage199/NOTES.md before any code. The user said "Ok" to writing the rules; the GPU job waits for their OK.
- 13 Dec 19:49 literature on memorisation remedies (multiview-crl-e0; nothing run). Saunshi et al. 2022 and HaoChen & Ma 2023: when augmented views of different samples never overlap (our case: training top-1 about 1.0), the contrastive loss has many equally good minimisers and the architecture and training decide among them. That fits the seed disagreement, and it fits stage 196: bigger moves never make two subjects overlap, and a higher temperature trades instance detail for group structure (Kukleva et al. 2023). Meehan et al. 2023: memorisation grows with training length and model size; Barlow Twins and VICReg memorise about 3x more than SimCLR and BYOL, so switching to them is not a remedy. Lee et al. 2021 (i-Mix: mix one view of two subjects, score against both partners' other views) is the remedy reported to help most on small training sets. Proposed to the user: an i-Mix arm and a linear-head arm (capacity), scored with stage 196's rules; waiting for an OK.
- 13 Dec 19:53 stage 199 built and stand-in tested (desktop session; TEST SUPERVISE199 PASSES: readout matches kernel_r2 and read_crop; end to end on 112 fake subjects; easy image targets reach held-out R² .94-.97). Run 2 caught test_score197.py putting the repository's own warm.py first on sys.path; the test now imports warm first, and the job asserts the cluster warm.py's path and hash. Not submitted; needs the user's OK. The user also said the method should use agnostic parcels only (FreeSurfer only as a yardstick) and asked about geometric features or parcels learned during training; proposed (nothing run) a stage 200 check of stage 197's stretch maps pooled in GEO grid boxes, then a learned template warp with T1 and FLAIR warps made to agree.
- 13 Dec 20:27 stage 200 claimed (next free now 201; desktop session) and its rules written (causal/stage200/NOTES.md), before any code or result. Agnostic parcels on ADNI: stage 197's stretch maps pooled in stage 156's GEO8 and GEO16 grid parcels and a new GEO64 grid (k-means on the same domain, about 4,500 voxels each, near the anatomical crops' size) instead of the anatomical crops. R200: GEO64's best parcel reads MT-MTL and DG-DGM own parts at least .05 above the anatomical T1 intensity reads (.083, .137). A shuffled-subject selection null is described. The user said "Sure" (to the rules, and to the stage 199 checks and submission). The stage 199 dry run passed its file checks but stopped at Run:ai's job list: the head node's runai login has expired; waiting for the user to log in.
- 13 Dec 20:32 stage 201 claimed and its rules written (multiview-crl-e0; the user said "Okay let's do that"): i-Mix (X) and a linear code head (L) on stage 131's 2 mm recipe, three seeds each, scored with stage 196's rules against stage 131's codes. Trainer: a copy of the cluster's warm.py with two flags, off by default. Next free number 202.
- 13 Dec 21:07 stage 200 built and stand-in tested (desktop session; TEST SCORE200 PASSES: helpers, end to end on 112 fake subjects with grid parcels and fake stretch maps, and the parcel check stops on swapped labels). Not submitted: the head node's runai login has expired; stages 199 and 200 go once the user logs in.
- 13 Dec 21:21 stage 201 built (multiview-crl-e0): 21 tests pass; check_copy passes (the copy of warm.py, both flags off, leaves the original's model exactly on a synthetic stand-in bank). Dry run passes up to Run:ai: the cluster's runai token has expired ("Authentication failed. the token has expired"), which stops every session's Run:ai submissions and watchers until someone runs `runai login`.
- 13 Dec 21:39 stages 199 and 200 submitted (desktop session) after the user renewed the runai login: burden-s199 (one A100) and burden-s200 (32 CPU cores); read-only checks passed for both; wait_s199.sh and wait_s200.sh watch them.
- 13 Dec 21:39 stage 201 submitted 21:38 (multiview-crl-e0), after the user logged in to Run:ai again: six A100 jobs `burden-s201-{imix,linhead}-s{42,1,2}`; wait_s201.sh (PID 3996812) watches and submits the scoring job. The cluster's runai login works again.
- 13 Dec 23:41 stage 199 read (desktop session): stopped on its "network trains" check, so R199 gives no verdict. Out of fold VENT −.09 (needs .13), MTL −.12, DGM −.19. Every fold's batch loss fell to .31–.34 in training mode, but the inner loss in evaluation mode never beat the mean (best 1.05–1.21) and swung up to 14.6. Likely cause, not verified: TailCode's default BatchNorm gauge (batch statistics in training, running ones at test), with the linear map to the targets fitted only on batch-normalized codes. Nothing learned about the anatomy. A rerun with gauge="running" needs a dated amendment and the user's OK. Stage 200 still running.
- 14 Dec 00:02 stage 200 read (desktop session): partly (DG-DGM), as expected. Stage 197's stretch maps through GEO64's best parcel read DGM's own part at .35 (anatomical T1 intensity .14, gain +.22) and MTL's at .11 (gain +.03, under .05). All checks passed; the shuffled-subject selection null's best parcel reads about zero. Best-parcel stretch reads by grid: MTL .10/.10/.11, DGM .22/.29/.35 (GEO8/16/64). WMH's own part also reads .37-.43 from the stretch maps (not in the rules). Next step is the user's choice.
- 14 Dec 05:40 stage 201 read (multiview-crl-e0). Training ended 05:22, scored 05:22–05:33. Gates G, A, T pass (C's replicas exact). **X, i-Mix: less memorisation, no gain in agreement** (Δ_B +.404, five times the margin; the seeds agree a little less, D −.039 [−.048, −.032]; anatomy level, −.005). **L, linear head: described as it comes** (more memorisation, Δ_B −.254; agree less, D −.072; anatomy level, +.005). i-Mix turns the memorised seed-specific part into noise, not shared content. Taken with stage 196, memorisation and seed agreement move separately: removing memorisation does not make the seeds agree. Expectations: X half right, L wrong. Reading in causal/stage201/NOTES.md.
- 14 Dec 08:09 literature on why seed agreement is low and how to keep fine anatomy (multiview-crl-e0; nothing run). Where our setup departs from the literature: (1) scale: brain-MRI SSL pretrains on about 10^4 scans or adds weak labels (Dufumier et al. 2021; AnatCL 2024); identifiability results are population-level and mostly tested on synthetic data; (2) we read the head's output, while SimCLR practice discards the projection head because it throws information away (Chen et al. 2020; Gupta et al. 2022; Jing et al. 2022); (3) InfoNCE assumes isotropic latents; anisotropic content collapses (Rusak et al. 2024, AnInfoNCE); (4) easy features suppress others in contrastive losses, much less in autoencoders (Chen, Luo & Li 2021). Seed-level agreement of contrastive codes is rarely reported; the papers report probe accuracy. Remedies named: a cosine temperature schedule (Kukleva et al. 2023: both group-wise and instance features), reading pre-head features, seed consensus (idea 4). Nothing claimed.
- 14 Dec 08:37 stage 202 claimed and its rules written (multiview-crl-e0; the user said "Ok can you implement the temperature cycling"): Y, the global InfoNCE's temperature on Kukleva et al.'s cosine schedule (1.0 → 0.1 → 1.0, period 4,000 steps, five cycles), stage 131's 2 mm recipe otherwise, three seeds, against stage 131's codes with stage 196's T described. Rules S and A as stage 196's, plus rule F (the measures' own parts, same margins). Next free number 203. The Run:ai jobs wait for the user's OK.
- 14 Dec 09:04 stage 203 claimed (desktop session; the user said "Yes sure" to a readout-only check of combining parcel sizes): stage 197's stretch maps through GEO8+GEO16+GEO64 together and through three 64-box grids together, each against GEO64 alone at matched width. Rules next in causal/stage203/NOTES.md; the CPU job needs the user's OK.
- 14 Dec 09:06 stage 203 rules written (desktop session; causal/stage203/NOTES.md): P (GEO8+GEO16+GEO64, 8 components per box, 704 features) against GEO64 alone at 11 per box, and S (three 64-box grids, seeds 156-158, 1,536 features) against GEO64 at 24 per box; kernel readout with its width grid scaled by 64/d; gain .05 on MTL and DGM own parts; stage 200's GEO64_35 and GEO64_03 reads must recompute. Expectation: neither helps.
- 14 Dec 09:20 stage 202 built (multiview-crl-e0): 21 tests pass; check_copy passes (the copy, flag off, and a flat cycle leave the original's model exactly; the cycle trains and changes it). Not dry-run or submitted: both wait for the user's OK.
- 14 Dec 09:22 stage 202 submitted (multiview-crl-e0) after the user's "yes": dry run passed; three A100 jobs `burden-s202-s{42,1,2}`; wait_s202.sh (PID 118946) watches and submits the scoring job.
- 14 Dec stages 204, 205 and 206 claimed (multiview-crl-b9; next free now 207). The user, shown memorisation options after stages 184–202, said "can we test: 1, 5,6 and 7 please": 204 seed agreement across stage 193's checkpoint exports (no training); 205 a smaller backbone, weight decay and dropout on stage 131's 2 mm recipe; 206 the recipe plus a reconstruction term. Rules next, in each stage's NOTES.md, before any code runs.
- 14 Dec 10:21 stage 203 built and stand-in tested (desktop session; TEST SCORE203 PASSES: helpers, end to end on 112 fake subjects with stage 200's scorer run first for the parity reads, and the parity check stops on a moved read). First run stopped by a 30-minute time limit, not a failure. Not submitted: the read-only cluster checks and the CPU job need the user's OK.
- 14 Dec 10:24 stage 203 submitted (desktop session) as burden-s203, 32 CPU cores, after the read-only checks passed; the user said "yes". wait_s203.sh watches it.
- 14 Dec stages 204–206 built (multiview-crl-b9): rules in each NOTES.md were written first. 204's dry run passes; 205/206's trainer copy check is running on the PC. Nothing submitted; each job waits for the user's OK.
- 14 Dec 10:37 the user (desktop session): "i dont want to use them in the final training" about stage 197's stretch maps. They stay a diagnostic only, never model inputs or training targets. Stage 203 (running) uses them only to choose a box layout; asked whether a model that learns its own warp is acceptable.
- 14 Dec 10:40 stage 204 read (multiview-crl-b9): E agreement falls late (the 2 mm seeds agree most at step 10,000, a .786, against .721 at 20,000; +.064 [+.059, +.071]); L no help (each seed's held-out loss is lowest at 18,000–20,000). An earlier code agrees more but no label-free signal finds it, and anatomy is about .02 lower there. Reading in causal/stage204/NOTES.md.
- 14 Dec 10:39 the user (desktop session): "i dont understand why you are so hung up on stretch maps or warping. i dont want to use either". The learned-warp model is dropped. Stretch maps and registration outputs are not model inputs, targets or design probes. Stage 203 (running) answers a question about that dropped route; asked the user whether to delete burden-s203.
- 14 Dec 10:40 stage 203 withdrawn (desktop session): burden-s203 deleted with the user's OK ("yes") after its checks passed and before any set was read; no verdict. Stage 199 rerun next (the user: "yes").
- 14 Dec 11:00 stage 199 run 2 submitted (desktop session) as burden-s199b, one A100, after amendment A1 (TailCode gauge "running") and its stand-in test: with the running gauge the network's training-mode and evaluation-mode predictions agree exactly; with the BatchNorm gauge they differ by up to 0.86 SD, the first run's suspected cause. The user said "yes". wait_s199b.sh watches it; results to causal/stage199/run2/.
- 14 Dec 11:11 stage 207 claimed (multiview-crl-e0): does the 1 mm contrastive code hold content the 2 mm code does not? Each code predicted from its own resolution's other seeds after the other resolution's codes, both directions; null and power simulation on the PC first; no training. The user asked "how can this be" about 1 mm adding nothing, then said "sure" to the check. The CPU job needs the user's OK.
- 14 Dec 11:25 stage 207 built (multiview-crl-e0): resolution207.py with stage 188's kernel readout unchanged; 14 tests pass. Calibration: spread 0.6 gives the null's W .86, matching the real 2 mm. The null's A values lie within ±.002, so g* will be near zero; amendment A1 adds A1 − A2 (paired), described, before any ADNI result. Simulation running (PID in causal/stage207/sim.pid). The CPU job needs the user's OK.
- 14 Dec 11:52 stage 199 run 2 resubmitted (desktop session) as burden-s199b on any GPU type, with the user's OK ("yes"). The 11:00 job was preempted at 11:05 because nglazman was over its 1-GPU quota, then waited on full A100s; it was deleted. Stage 202's seeds (multiview-crl-e0) hold the project's GPUs.
- 14 Dec 12:07 stage 207 simulation read and amendment A2 (multiview-crl-e0), before any ADNI result: g* .0049 (80 null runs, W .86). Under the rule as first written, power fell as the planted effect grew (.95/.75/.45 at .02/.05/.10), because 1 mm-only content leaks into A2 (median .06–.14 of A1). Amended: each side must exceed g* + 0.2 × the other; null 77/80 same content, power 1.00 at all three sizes. The rule as first written is printed beside it. The user said "yes" to the dry run and submission.
- 14 Dec 12:09 stage 207 submitted (multiview-crl-e0) as burden-s207 (CPU) after the user's "yes". The dry run's checksum loop had checked only seed 42's 1 mm export (ssh read the loop's stdin); fixed, then all three matched stage 192's. wait_s207.sh reads the rules.
- 14 Dec 12:13 stage 207 read (multiview-crl-e0): 1 MM ADDS (amendment A2; as first written: they differ). A1 +.091 [+.084, +.097] of a 1 mm code is content the other 1 mm seeds share and the 2 mm codes do not predict; A2 +.017; D +.074. The 1 mm-only part reads FreeSurfer anatomy .159 and acquisition .092 (about .015 of the code is table anatomy the 2 mm codes lack); most is unnamed by either. So 'no gain at 1 mm' was the table's view, not the code's. Resolution and the network's change in reach are not separated.
- 14 Dec 12:27 stages 205 and 206 submitted (multiview-crl-b9) after the user's "sure let's submit": the trainer copy check passes (flags off and neutral settings equal the cluster original exactly; all four arms train and reload) and the dry run passes. Twelve A100 jobs (`burden-s205-{n,w,d}-s{42,1,2}`, `burden-s206-r-s{42,1,2}`); `causal/stage205/wait_s205.sh` scores and reads the rules.
- 14 Dec 12:54 the user's new tables evaluated (multiview-crl-e0; counts and aggregates only, on the PC; nothing to the cluster). `new_data_3/` (git-ignored as *.csv) adds two tables; its other seven are byte-identical to `new_data_2/`'s.
  - **`ADNI_PICSLASHS_14Dec2026.csv`** (UPenn ASHS hippocampal subfields from the dedicated T2 hippocampal scan; 4,126 rows, 1,907 subjects, ADNI2/3/4): per side CA1, CA2, CA3, DG, SUB, ERC, BA35, BA36, PHC, MISC, SULCUS, CA, HIPP volumes, ICV, T2 QC per side (−1 to 4; its meaning needs the data dictionary; level 3 behaves worst: left–right CA1 r .54 against .80–.86). CA2 (median 1 mm³) and CA3 (50 mm³) are too small to use; MISC and SULCUS are not anatomy.
    - Coverage, PC estimate over the 1,796 registered subjects (the bank keeps 1,552): a row on the bank visit's day for 1,401 (1,382 with all 14 core volumes); on the bank's own T1 image 1,265.
    - Beyond FreeSurfer (1,472 subjects with both on one T1 image, any visit): FreeSurfer's whole table predicts the core subfields at held-out R² .15–.67. CA1 and DG are mostly whole-hippocampus volume (ASHS's own total explains .84–.94). The MTL cortex (ERC, BA35, BA36, PHC) and subiculum are explained least (.15–.49). The part the table leaves agrees between sides at r .29–.53, so part of it is a subject-level signal (or shared T2-scan quality, untested).
  - **`ADSP_PHC_PET_Tau_Detailed_14Dec2026.csv`** (harmonised tau PET SUVR, inferior cerebellum reference; 2,278 scans, 1,325 subjects): flortaucipir 2,150, MK-6240 86, PI-2620 42 ("DO NOT COMBINE TRACERS": flortaucipir only); Braak composites B12 (identical to entorhinal here), B3–B6, meta-temporal, and every FreeSurfer region; image QC fails 10.
    - Coverage (flortaucipir, QC pass), PC estimate: 1,124 of the 1,796 have a scan; nearest within 90 days of the bank T1 637, within 365 days 827.
    - FreeSurfer's whole table predicts regional tau at held-out R² .07–.26 (entorhinal .18, meta-temporal .26; 923 subjects, FreeSurfer within 90 days).
- 14 Dec 12:55 stage 208 claimed (multiview-crl-e0): the codes read against the user's new ASHS subfield and tau PET tables (new_data_3/), including stage 207's 1 mm-only part. The user said "yes" to writing the rules and copying the two tables to the cluster. The CPU job needs the user's OK.
- 14 Dec 13:01 stage 199 run 3 submitted (desktop session) on CREATE, Slurm job 39300075: amendment A2, the dense readout (DenseReadout3d on the backbone's 24³ map, 6³ flattened, same 20-unit code) in place of TailCode pooling. Working copy /scratch/users/k24058220/crl199 (code and 33 inputs, 7.9 GB, from Run:ai through the PC's memory; the user: "yes it's ok"). Run 2 (pooled) continues on Run:ai.
- 14 Dec 13:10 stage 208 rules written and built (multiview-crl-e0). Tables on the cluster at adni/stage208/tables/ (copied 12:56, sha256 equal). ASHS T2 QC decoded from the raters' comments (0 unusable, 1 poor, 2 okay, 3 good, 4 very good; ≥ 2 kept). Amendment A1 13:07, before the full simulation: the 1 mm generator matched to stage 207's real W/X/A1, and three signal levels with margins from the nearest. 13 tests pass. Simulation running. The CPU job needs the user's OK.
- 14 Dec 13:13 stage 199 run 3 (CREATE job 39300075) may now start on gpu or biomed_a100_gpu (scontrol update; the user asked about biomed). Run 2 folds 0-1 held-out reads near zero (VENT .05, .03; MTL -.03, -.01; DGM .00, -.02), kept step 1750 in both: the pooled network fits training batches but not held-out subjects.
- 14 Dec 13:14 stage 199 run 2 stopped (desktop session; the user: "ok stop run 2"): burden-s199b deleted at fold 2 of 5, no verdict. Folds 0-1 held out VENT .05/.03, MTL -.03/-.01, DGM .00/-.02 (kept step 1,750 in both; the batch loss kept falling while the inner loss rose). Run 3 (dense, CREATE job 39300075) is the live comparison.
- 14 Dec 13:50 stage 208 submitted (multiview-crl-e0) as burden-s208 (CPU) after the user's "yes". Simulation 13:07–13:47: m_F .009–.015, m_P .010–.011 across the three levels; P's null false-positive rate about 6%; P finds a .02 1 mm-only share in 95–100% of runs, F in 0–20%. The dry run first stopped at panel_check.py, which the cluster keeps in stage90/; the job's path and check were fixed.
- 14 Dec 13:54 stage 208 read (multiview-crl-e0): F no difference beyond noise; P carries, but unconfirmed. Post hoc: every code reads the beyond-FreeSurfer subfield targets below zero (M −.03 to −.04), because the residualization was cross-fitted on the readout's own folds; a synthetic code with nothing beyond the table gives −.053. The simulation never entered that regime, so P's margin is not validated. Described: the whole subfields are read at M .115–.129 (autoencoder level or slightly ahead; 1 mm no better than 2 mm), and adding a 1 mm code to the three 2 mm codes helps them (P whole +.032 [+.018, +.044]): subfield-volume information, not shown to be finer. A corrected design is needed.
- 14 Dec 14:03 stage 209 claimed (multiview-crl-e0): stage 208's corrected beyond-FreeSurfer test. Each code's gain over FreeSurfer's table plus acquisition when both predict the subfields in one cross-fitted model, and the 1 mm-only content's gain over three 2 mm codes; the null is simulated with the same pipeline. The user said "yes and run it".
- 14 Dec 14:17 stage 199 run 3, second copy, submitted on Run:ai as burden-s199d after the user asked ("can you also submit to runai because create seems to be very slow"): same supervise199.py (e79372dd02f8) and arguments as CREATE's job 39300075, which still waits. Read-only checks passed first. Started 14:16 on a V100 (preemptible: the project is over its quota). The first copy to finish is run 3's reading; the user is asked then about stopping the other. Watcher wait_s199d.sh, results to causal/stage199/run3_runai/.
- 14 Dec 14:21 stage 209 submitted (multiview-crl-e0) as burden-s209 (CPU), under the user's "yes and run it". Simulation 14:06–14:19: null G −.014 (the kernel's cost), m_G −.010, m_P .0085; P's null false positives 4 of 80; power 1.00 for P at .02 and .05 and for G at .05.
- 14 Dec 14:25 stage 209 read (multiview-crl-e0): G 2 mm adds nothing detectable; G 1 mm unresolved; P carries, barely. No code, at either resolution and under either objective, adds detectably to FreeSurfer's table in predicting the ASHS subfields (G −.004 to −.010; the null's cost is −.014, power runs +.07 to +.10). P +.010 [+.005, +.016] against m_P .0085, a small fraction of the smallest simulated share (+.067 at .02): the 1 mm-only content carries at most a trace of subfield anatomy. Stage 207's 1 mm-only content stays mostly unnamed.
- 14 Dec 14:37 stage 210 claimed (multiview-crl-e0): the 1 mm contrastive code at 64 units (stage 157's recipe, --content-units 64), seeds 42, 1, 2, each a chain of 48-hour jobs on CREATE's 80 GB A100s. CREATE was checked read-only first: stage 157's stage folder and 1 mm bank are intact (15 arrays dated 8 Dec; pinned code checksums as stage 157 recorded). The user said "let's start training a wider contrastive model", then chose 64 units and "three seeds but split across jobs".
- 14 Dec 14:39 stage 210 submitted on CREATE (multiview-crl-e0): the 1 mm contrastive code at 64 units, seeds 42, 1, 2, each a chain of three 48-hour links (jobs 39302594–39302602). The dry run passed (the bank at stage 157's sizes, the pinned code at its checksums). wait_s210.sh watches every 10 minutes and streams each export to Run:ai. About 38 hours per seed once running.
- 14 Dec 15:51 stage 199: two post-hoc notes in its NOTES before run 3's result (no rule changes): its own-part targets share stage 208's residualization construction (same five folds; absolute reads probably a few hundredths low, gains like for like), and a "cannot" from run 3 is one supervised recipe that memorises by step 500–750, not an upper bound. CREATE's copy (39300075) still pending; Run:ai's copy at fold 2 of 5.
- 14 Dec 16:05 stage 211 claimed and its rules written (this session): a frozen 3DINO-ViT check, the user's choice ("let's just start with 3dino; this already exists on my PC i believe") after asking to develop "start from a public pretrained 3D brain model". 3DINO's tokens pooled in the GEO16 grid parcels, 64 components each, stage 156's readout; rule R211 against the random-weight twin and the T1 components (+.05). Inputs: the 2 mm bank's T1 with the background set to each scan's lowest brain value, one crop box for everyone, resized to 112³. Not built or submitted yet.
- 14 Dec 16:27 stage 211 built and stand-in tested (this session): test_score211.py passes with the real 3DINO weights on the PC's GPU (token order, parcel pooling, background, readout, verdicts; end to end; three checks bite). Backbone exported to /data/natalia/dino/stage211_backbone (model.pt 7e1c1504b52a). Not submitted: needs the user's OK.
- 14 Dec 16:32 stage 199: CREATE's copy of run 3 (job 39300075) cancelled while still pending, after the user's "yes" to my recommendation; its watcher stopped. The Run:ai copy (burden-s199d) is run 3's reading.
- 14 Dec 16:35 stage 211 amendment A1 (before any result; never run): the rule's features become each GEO16 parcel's tokens side by side (each token to the parcel holding most of its voxels; no averaging), 64 components, kernel readout; the averaged parcels (AVG16) and the whole map (ALL) are described. The user asked "wait are we averaging instead of dense readouts?", then said "yes" to my recommendation.
- 14 Dec 16:53 stage 199 run 3 read (the Run:ai copy, burden-s199d, dense readout): R199 IT CANNOT. MTL −.032 [−.065, +.001], DGM +.027 [−.008, +.058] against the T1 components .083/.137 (gains −.116, −.110); VENT check passes (.244). Memorises (early states kept; training subjects .3–.9, held out about 0). Amygdala .08/.13 the only MTL structures above zero; ventricles read (lateral .27, fourth .53). The rules' stretch-map next step is marked superseded by the user's no-warping decision.
- 14 Dec 16:55 stage 211 A1 built and stand-in tested (score211.py 77cbc7234d5b); next the read-only checks and the submission (the user's "yes").
- 14 Dec 16:57 stage 211 submitted as burden-s211 after the read-only checks (the user's "yes"); started 16:56 on a V100. Code, adapter, backbone (1.2 GB) and 3DINO's model code copied with checksums; no ADNI data moved. wait_s211.sh watches it. Timestamps of 16:53 (stage 199 run 3 read) and 16:55 (stage 211 A1 built) corrected from hand-typed ones.
- 14 Dec 16:57 stage 202 seed 42's Run:ai job deleted on the user's "delete it". It had been preempted at 11:05 (step 1), and its 13:40 retry refused to overwrite the partial run folder, so the watcher marked it failed. Not resubmitted; the partial folder is kept. Scoring runs on seeds 1 and 2 (gate T); at 16:55 s1 was at step 19,850 and s2 at 15,350.
- 14 Dec 17:40 stages 205/206 (multiview-crl-b9): four runs (N s1, N s2, W s1, W s42) were preempted at 14:29 by another project's workload (Run:ai events: Evict, preempted). Run:ai's retries found the partial run folders and refused to overwrite, so wait_s205.sh marked them failed. Running: N s42 (step ~13,250), D s1 (~1,300); the rest are queued for GPUs. Not yet resubmitted: needs the user's OK.
- 14 Dec 17:50 stages 205/206 resubmitted (multiview-crl-b9) on the user's "yes" and "maybe dont require them to run on an a100": `job_train.sh` (f92a571b4cba) now moves a preempted run's partial folder to `adni/preempted/` and trains again from step 0 (a DONE run exits). `resubmit_s205.sh` deleted the ten jobs not running (four preempted, six never started), moved the four partial runs aside, resubmitted the ten with no node type (A100 or V100-32GB; a running full-size job uses ~10 GB) and restarted `wait_s205.sh`. N s42 and D s1 keep running on A100.
- 14 Dec 18:08 stage 211 read (burden-s211): R211 IT DOES NOT. MTL .086 [.065, .105] (twin .073, bar .083), DGM .094 [.074, .114] (twin .042, bar .137). Pretraining adds about .05 for DGM through a parcel, nothing for MTL; the class and mean tokens keep almost none (.01–.03). Checks pass.
- 14 Dec 19:51 stage 212 claimed and its rules written (this session; causal/stage212/NOTES.md): learned parcels (Ward clustering of voxels by how they co-vary across training subjects; no labels, no warps) against grid boxes of the same number and the anatomical masks, plain T1 intensities, the parcel chosen on training folds only. The user asked "so how do improve the parcel idea?" and said "Let's try that". Next free number 213. Not built or submitted yet.
- 14 Dec 20:24 stage 212 built and stand-in tested (this session; score212.py 7f2c4d3fe3f9): test_score212.py passes (the fast readout equals kernel_r2 column by column; Ward cut = scikit-learn's; end to end; three checks bite). Selection at n = 1,019 with stand-in parcels: the plain best of forty reads .114 where ten parcels carry .077; chosen on training folds .084. Not submitted: needs the user's OK.
- 14 Dec 20:37 stage 212 submitted as burden-s212 (CPU only) after the read-only checks, on the user's "Check and submit". score212.py, job_s212.sh and the two aggregate score.json files copied with checksums; no ADNI data moved. wait_s212.sh watches it.
- 14 Dec 20:51 stage 202: seed 1 done at 17:05. Seed 2 was preempted at about 17:38 at step 16,600 and its retry pod is Pending; the retry will refuse the partial run folder (no resume in this stage's warm.py), so gate T will fail with one seed unless seed 2 is restarted. The user is asked. Stage 210 seed 42 started on CREATE at 20:44 (arc-hpc-comp202, A100 80GB PCIe; 64 code units logged); seeds 1 and 2 are still queued.
- 14 Dec 20:58 stage 212 read (burden-s212, 20:37–20:52; checks pass): R212 MTL no better than boxes (both reach the mask), DGM worse than boxes. Chosen on training folds: boxes MTL .094, DGM .136 (both from 256 boxes, every fold); learned Ward parcels .082, .075; masks .083, .137. Ward's parcels were very uneven (277–30,095 voxels). Box count, not learned shape, is what lifts the agnostic reads.
- 14 Dec 23:11 stage 213 claimed and its rules written (this session; causal/stage213/NOTES.md): a two-view InfoNCE code per box over stage 212's 256 boxes (one small encoder per view shared by the boxes, the recipe's InfoNCE, 32 units per box, seeds 42, 1, 2), read like stage 212 against the boxes' T1 components. The user asked "why don't we just follow the theory and learn the representation per parcel?", then said "With infonce". Next free number 214. Not built or submitted yet.
- 14 Dec 23:14 stage 213 amendment A1 (before any result): the window is 26³, not 24³ (a GEO256 box reaches 9 voxels from its centre; with shifts of 3 the 24³ window would cut one voxel above).
- 14 Dec 23:30 stage 213 built and stand-in tested (this session; box_infonce.py eddcafc22b87, score213.py 916e6d4ef767): both test logs pass (the loss equals warm.py's recipe InfoNCE; a toy bank's per-box latents read from the trained codes at R² .94–.97 against .17 or less with random weights; the scorer's bar recomputes stage 212 exactly; the checks bite). 53 minutes per seed and 10.2 GB peak on the PC's RTX 3090 at the real size. Not submitted: needs the user's OK.
- 14 Dec 23:32 stage 213 submitted after the read-only checks, on the user's "Check and submit": burden-s213-s42, -s1, -s2 (one GPU each, any type). Code and stage 212's aggregate report copied with checksums; no ADNI data moved. wait_s213.sh submits burden-s213-score (CPU) once all three are DONE.
- 14 Dec 23:42 stages 205/206 (multiview-crl-b9): N s42 (step 13,500) and D s1 (step 1,700), left on A100 at 17:50, were preempted at 17:39 (Run:ai Evict). Run:ai's login had also expired (the user logged in again). On the user's "yes let's do a", `resubmit_s205.sh` resubmitted both with any GPU, from step 0 (partial runs in `adni/preempted/`), and restarted `wait_s205.sh`. The other ten were at steps 8,750–12,250 at 23:14.
- 14 Dec 23:40 stage 202 seed 2 restarted from step 0 on the user's "Let's do 1". Its partial run folder (to step 16,000) was renamed `.preempted` on Run:ai and its training log copied aside, so the Pending retry (unchanged job_s202.sh) trains afresh, about 8 h once it gets a GPU. wait_s202.sh, unchanged and still running, scores seeds 1 and 2 at DONE_s2. If it is preempted again, resume gets added first.
- 14 Dec 23:40 stage 210: all three seeds started on CREATE between 20:44 and 20:59 (arc-hpc-comp202, A100 80GB PCIe), each holding 58,803 MiB (stage 157's 57.4 GiB) with 64 code units. Step-0 held-out top-1 .127/.125/.162; at 23:40 steps 1,550/1,450/1,550 at 5.7–6.0 s/step, so about 32 h each. Stage 202 seed 2's retry was still Pending.
- 15 Dec 02:01 stage 213 read (checks pass): R213 MTL no different (per-box InfoNCE codes .081–.086 against the boxes' T1 components .094), DGM less (.057–.072 against .136, all three seeds worse). VENT's own part reads more from the codes (.21 against .17). Untested explanation: InfoNCE keeps what both scans show; deep grey's contrast is weak on FLAIR.
- 15 Dec 06:57 stage 214 claimed and its rules written (this session; causal/stage214/NOTES.md): stage 213's per-box InfoNCE code with each box's T1 paired with a second, separately augmented copy of the same T1 (shift, intensity, noise) instead of FLAIR. R214b tests whether the FLAIR pairing explains stage 213's deep-grey loss. A toy check comes first. The user said "Ok let's do that". Next free number 215.
- 15 Dec 07:00 stage 214's toy check fails by its letter (before any job): the T1–FLAIR code keeps the T1-only latent at held-out R² .42–.71 (rule: at most .3), down from .66–.80 with random weights; the T1–T1 code keeps both latents (.67–.94). Returned to the user, as the rules say.
- 15 Dec 07:10 stage 214 amendment A1: runs on ADNI although the toy check failed (the user: "Let's run the t1-t1 run"). Stage 215 claimed and its rules written: stage 213's three runs continued from 20,000 to 40,000 steps, read against their own 20,000-step codes (the user: "let's continue the ADNI training to see if it improves"). Next free 216.
- 15 Dec 07:22 stages 214 and 215 built, tested and submitted on the user's instruction: burden-s214-s{42,1,2} (T1–T1 per-box codes, 20,000 steps) and burden-s215-s{42,1,2} (stage 213's runs continued to 40,000 steps). Tests pass (box_t1t1, box_continue, the shared score_codes.py). Watchers wait_s214.sh and wait_s215.sh submit the CPU scoring jobs. No ADNI data moved.
- 15 Dec 08:55 stages 214 and 215 read (checks pass). 214: the T1–T1 per-box code reads less than the T1–FLAIR code for every structure (MTL .02–.03, DGM .03–.06; top-1 1.00), so the FLAIR pairing does not explain the deep-grey loss (R214b no). 215: 40,000 steps read as 20,000 (R215 no different for MTL and DGM). The boxes' T1 components stay the bar.
- 15 Dec 09:01 stage 202 seed 2's retry started at 08:56 (A100 40GB) and trains from step 0 (step 100 at 09:01, 1.2 s/step); it ends around 17:00, then wait_s202.sh scores seeds 1 and 2. Stage 210 at 06:51: steps 5,900/5,500/5,850; held-out top-1 at step 4,000 .32/.29/.78, as uneven as stage 157's 20-unit seeds there (.71/.47/.36).
- 15 Dec 11:04 stage 216 claimed and its rules written: stage 215's runs continued from 40,000 to 80,000 steps, read against their own 40,000-step codes (the user: "yeah let's do that"). Next free number 217.
- 15 Dec 11:11 stage 216 built, tested and submitted (burden-s216-s42, -s1, -s2: stage 215's runs continued to 80,000 steps). No ADNI data moved.
- 15 Dec 12:45 stage 217 claimed and its rules written: stage 212's 256 boxes read from 1 mm T1 voxels (bank_n4_192, stage 190's grid offsets and alignment check) against 2 mm. Next free number 218.
- 15 Dec 12:57 stage 217 built, tested and submitted (burden-s217, CPU): 1 mm against 2 mm T1 components of the 256 boxes. No ADNI data moved.
- 15 Dec 13:08 stage 217 read (checks pass): 1 mm T1 components of the 256 boxes read as 2 mm (MTL .087 against .094, DGM .133 against .136; R217 no different for both).
- 15 Dec 13:30 stages 205 and 206 read (multiview-crl-b9; gates pass; all arm seeds on V100, C on A100). R (reconstruction term): A REMEDY: agree more (D +.051), anatomy level (A −.001, F +.006), memorises less (Δ_B +.286, mostly because its seed-specific part is small); T1–FLAIR match lower than C's; the 64-unit autoencoders predict it more (.81 against .74). N (backbone halved): agree less (−.098), memorises more. W (weight decay .1): agree more at the margin (+.030), else level, F unresolved. D (head dropout .2): costs own-part anatomy (−.040), memorises less (+.200), agreement unchanged.
- 15 Dec 13:30 stage 216 read (checks pass): R216 no different for MTL and DGM (80,000 against 40,000 steps). Over 20,000 to 80,000 the per-box codes gain slowly: MTL reaches the box components (.095–.096 against .094), DGM rises to .076–.097 (components .136).
- 15 Dec 13:35 stage 218 claimed and its rules written: stage 216's runs continued from 80,000 to 160,000 steps (the user: "let's double the training"). Next free number 219.
- 15 Dec 13:41 stage 218 built, tested and submitted (burden-s218-s42, -s1, -s2: stage 216's runs continued to 160,000 steps). No ADNI data moved.
- 15 Dec 13:47 this session (774476b4) overwrote multiview-crl-b9's causal/stage219/NOTES.md at 13:46 by mistake: it claimed 219 without re-reading HANDOFF, whose free number had moved to 221. b9's rules for stage 219 are lost from disk; b9 was told by message, and the file now holds a notice. This session's rules moved to stage 221 (feature extraction from the per-box codes). Next free number 222.

- **15 Dec, about 14:05: stage 222's rules written (desktop session 21539cb7; `causal/stage222/NOTES.md`).** The user
  asked for candidate reasons why the contrastive seeds agree less than the autoencoder's on ADNI, then said "Draft
  the rules" to the matched-architecture control. On ADNI the two objectives never shared a network (synthetic: they
  do, and the contrastive seeds agree more). Arm A: reconstruction alone on C's network and pipeline; arm E: the
  recipe's InfoNCE on `train_ae.py`'s encoder. Rules O and N against CV (or C) and ae20, margin .03. Not built;
  nothing submitted.
- 15 Dec 14:03 stage 221 built and stand-in tested (score221.py; test passes: two shared latents keep exactly two components, seeds agree, the 80,000-step fallback works). Waits for stage 218's result and the user's OK.
- 15 Dec 14:20 stages 219 and 220 built (multiview-crl-b9) after the user's "letr's do 1 and 2"; neither submitted. 219 (no training: does R keep C's content, rule K; is its extra agreement in what T1 and FLAIR share, rule H): 9 tests pass; its simulation sets m_H at the .03 floor (null 95th percentile .027) and reads planted scan-specific and shared-content arms right in 94% and 100% of draws; dry run passes. 220 (training: cross-view reconstruction X and stage 131's recipe on V100s, CV): `warm.py` f7e9b6412679 adds `--recon-target`; its copy check passes (flags off equal the original exactly, R equal to stage 205's copy exactly, X trains and reloads); 11 scorer tests pass; dry run passes (six V100 jobs, A100 nodes excluded). Session 774476b4 overwrote stage 219's NOTES.md at 13:46 by mistake and said so; restored unchanged; it took 221.
- 15 Dec 14:36 stage 219 read (multiview-crl-b9; `burden-s219` submitted 14:33 on the user's "yes", ran in two minutes; gates T and R pass, R exact). K: LOSES PART (R → C .632 against C → C .724, D_K −.092; G +.139 holds, kept share κ .34). H: SHARED CONTENT DISPLACED (new subjects: s R .505 against C .566, Δ_s −.060; Δ_new +.027). Reading: R trades part of C's content for agreement; its extra agreement is scan-specific (a_new − s .18 against C's .09). Stage 206's row and notes now say so. Expectation (K keeps) wrong. Stage 220 (X and CV, six V100 jobs) submitted 14:31; `wait_s220.sh` scores and reads it.
- 15 Dec 14:47 stage 221 amendment A1 (before any result; the user asked to work in "the correct number of latents per block for identifiability"): per box, the paper's shared part (adni_width.unseen_variates, .5 and the shuffled 95th percentile), charts at widths 1, 2, … with the M5 rule (worst-direction 95% bound at most .10), features = the chart code at that width; R221(b) now on whole blocks (kernel ridge across seeds).
- 15 Dec 14:51 stage 221 (this session): amendment A1 in place (per-box label-free width by the paper's chart rule, widths 1-8, 3 restarts) and score221.py rewritten; its stand-in test is rerunning (test_score221.log; the first run failed on an over-sharp toy map, since replaced and noted in NOTES). Not submitted: needs stage 218's result, a passing test and the user's OK. Stage 218 is training on Run:ai (wait_s218.sh copies the result back by itself). Session stopped at the usage limit.
- 15 Dec 14:52 stage 202 read (seeds 1 and 2; gates pass): ARM Y COSTS ANATOMY, NO GAIN IN AGREEMENT. D −.052 [−.069, −.041], Δ_A −.033 [−.040, −.024], Δ_F −.053 [−.063, −.045], memorises less (+.105). Described: P .936 against C's .810, but two of Y's 20 directions do not carry across seeds (−.55, −1.30); the autoencoders predict Y at a .015; held-out top-1 .34/.70. Expectation wrong.
- 15 Dec 17:11 stage 221 rebuilt after A1 and stand-in tested: test_score221.py passes (a toy box with two latents and their curves charts to width 2, bound .046; its block holds the latents at R² .99). Waits for stage 218 (step 147,000 at 17:06) and the user's OK.
- 15 Dec 17:45 stage 221: the cluster keeps stage 90's older adni_width/chart_check/pool_check copies in its stage90/ folder, so submit_s221.sh now copies the PC's ten width-code files (those the test ran) into stage221/ and the job asserts they load from there; the check passes in a copy of the cluster layout. Still waits for stage 218 (step 159,000 at 17:42) and the user's OK.
- 15 Dec 18:00 stage 221: global share parallelised (same computation; equals the serial one exactly); test_score221.py passes again. Stage 218's scoring job (burden-s218-score) submitted by its watcher at 17:48.
- 15 Dec 18:00 stage 223 claimed and its rules written (desktop session 4de5af39; the user: "Write the rules"): the 256 boxes' FLAIR components against their T1 components (R223a: is the T1 bar the bar for a T1–FLAIR content code?) and the per-box codes against the FLAIR read (R223b). Noise check first (`causal/stage223/noise223.py`: the .02 rule fires 0–4% with no difference at n = 1,019). Not built; needs the user's OK to submit.
- 15 Dec 18:09 stage 218 read (copied back 18:09): R218 MTL and DGM no different (no seed moves .02 against 80,000 steps). At 160,000 steps MTL .101–.104 vs components .094 (intervals cross zero), DGM .085–.105 vs .136 (below), VENT .19–.22 vs .17 (above); vs 20,000 steps MTL +.02, DGM +.03 (above zero). Stage 221 takes the 160,000-step codes; waits for the user's OK.
- 15 Dec 18:11 stage 221 submitted (the user: "Check and submit"): checks passed, scorer and the PC's ten width-code files copied into the cluster's stage221/ with checksums, `burden-s221` (32 CPUs) running under `wait_s221.sh`.
- 15 Dec 18:36 stage 223 built and tested (desktop session 4de5af39): score223.py, test_score223.py (passes; the masks, T1 boxes and codes recompute exactly on the stand-ins; each check bites, including noise in place of the bank's FLAIR), job_s223.sh, submit_s223.sh, wait_s223.sh. Stage 218 read no different, so R223b reads the 160,000-step codes. DRY=1 submit passes. Not submitted: needs the user's OK.
- 15 Dec 18:37 stage 223 submitted with the user's OK ("Submit it"): burden-s223 (CPU, 32 cores); wait_s223.sh copies back score.json, rules.txt and the log.
- 15 Dec 18:57 stage 223 read (desktop session 4de5af39): R223a the T1 bar overstates for MTL (+.057) and DGM (+.074), VENT level; R223b above for MTL (3 of 3) and DGM (2 of 3). The two views' codes differ (T1-view higher by .02-.05); claim at least the FLAIR read. Reading in causal/stage223/NOTES.md.
- 15 Dec 19:00 stage 222 built and checked (desktop session 21539cb7; the user: "Build it"): warm.py copy 1ce1815b5411 with `--recon-only` (A) and `--backbone ae` (E); check_copy passes (flags off: the original's model exactly; both arms train from their untrained twins; A's InfoNCE trains nothing); check_export passes (the job's final and step-10,000 exports, both arms); 13 scorer tests pass; DRY=1 submit passes. Amendment L1 before any run: E's gate L reads its training InfoNCE (C's falls 8.4–9.5 → .02), not top-1 (untrained E already .42 of 32). Not submitted: needs the user's OK.
- 15 Dec 19:07 stage 222 submitted with the user's OK ("Yes, submit"; desktop session 21539cb7): checks passed, eight files copied into the cluster's stage222/ with checksums, `burden-s222-{a,e}-s{42,1,2}` created (V100); `wait_s222.sh` watching. Side effect: at 19:06:54 the scheduler evicted stage 221's CPU job (`burden-s221`, "bin packing") and restarted it on another node at 19:07:06; not touched.
- 15 Dec 19:28 stage 222 amendment L2 (the user: "Yes, amend"; desktop session 21539cb7): A's gate L reads its training reconstruction loss (at most half from step 50 to 20,000), not the held-out loss, since ae20 itself reaches only 39% of its start on new subjects and R's training loss 41–42%, every seed must pass and a failed gate blocks both rules. Seen at the time: A's step-0 held-out losses and seed 1's step-50 line only. remedies222.py 9f1456921f24 on the PC and the cluster; 13 tests pass.
- 15 Dec 22:25 stage 221 read: R221 passes by its letter (shared part in every box; cross-seed block R² median .754 ≥ .70), but the label-free width finds no small width: 239–241/256 boxes per seed wider than 8 (median 25 of 32 directions shared; width-8 worst bound median .83). Blocks mostly box-specific (global share .08). The causal stage needs rules for turning ~25-dim blocks into nodes; the user decides.
- 15 Dec 22:29 stage 223 caveat (desktop session 4de5af39, after the user relayed Codex's point that T1 and FLAIR are read from different cells): the bank's T1 and FLAIR were registered to MNI separately; FLAIR to its own T1 is off by a median 1.4 mm at the deep grey (90th pct 4.3; 150 subjects, align_check.py). Stage 223's reading suspended; affects every T1–FLAIR model at fine scale.
- 15 Dec 22:31 stage 225 claimed and rules written (the user chose "Top shared directions" after stage 221): one node per box (first shared T1–FLAIR direction), 32 most seed-stable boxes, tiered PC with age/sex/APOE4, biomarkers and cognition, permutation null; R225 (a) beyond chance, (b) stable across seeds. Not built yet.
- 15 Dec 22:39 stage 225 built and stand-in tested (test_score225.py passes: planted box→MMSE edge found and oriented, null finds none, coverage drops, verdicts). Waits for the user's OK to submit.
- 15 Dec 22:39 stage 224 amended (desktop session 4de5af39): the split dropped; with the user's OK ("Yes, co-register") each FLAIR is registered rigidly to its own T1 on the PC (coreg224.py; rules 22:35; self-test passes); full run started 22:38, output /data/natalia/ADNI_flair_on_t1/ (outside the repo).
- 15 Dec 22:40 stage 225 submitted (the user: "Check and submit"): checks passed, `burden-s225` running under `wait_s225.sh`.
- 15 Dec 22:45 stage 225 read: R225 'a stable box-to-cognition graph' — the same two adjacencies in every seed, box 224 (right inferior lateral ventricle) with ADAS-13 and FAQ; null 0; survive the global factor. Biomarkers dropped by the 70% rule; 730 complete cases. Stable boxes mostly global/ventricular.
- 15 Dec 23:10 stage 225 A1 (40% coverage, floor 300, panels dropped by the cases they cost) written, built, tested and submitted as burden-s225a1 (the user: "yes let's do that").
- 15 Dec 23:15 stage 225 A1 read: 40% coverage keeps plasma and tau PET, 303 complete cases; no box-to-cognition graph (box 224–FAQ in seed 1 only); biomarker chain APOE4–Aβ42/40–pTau217–tau PET in all seeds, adjacent to no box or cognitive score. Power vs explaining-away unresolved (same-303 run without biomarkers would separate them).
- 16 Dec 00:08 stage 224 read (desktop session 4de5af39): fails as written (93.4% corrected, needed 98%); residual .03 mm and Dice up pass; 117 held back (58 correct large corrections held by a too-strict plausibility rule; 59 disagreeing starts). Amendment A1 proposed, not applied.
- 16 Dec 07:16 stage 210 seeds 42 and 2 exported to Run:ai (06:53, 07:14; sha256 match). Step 20,000 held-out top-1 .825/.918 (stage 157's 20-unit .93–.96), training .998/1.000, one 48-h link each (about 34 h to export), peak 58,805 MiB. Seed 1 at 18,650 at 07:13, due about 10:00.
- 16 Dec 08:47 stage 224 amendment A1 applied (the user: "Apply A1", recorded 08:27 before any amended result) and run on the 117 held-back subjects (`coreg224_a1.py`; check: the refit reproduces the as-run fits exactly). Under A1 it fails by one subject: 1,740 of 1,776 corrected (97.97%; needs 1,741). Residual at the deep grey .032 mm and mask Dice up (.965 to .973) pass. Of the 117: 55 of 58 plausibility cases corrected (3 fail the residual rule, .31–.85 mm), 26 of 59 disagreeing cases resolve with nine starts. 36 held back, 13 of them kept by the bank's Dice cut. The user decides whether to use the corrected root and copy it to the cluster.
- 16 Dec 08:31 stages 220 and 222: all twelve runs trained to step 20,000 by 05:45; both watchers had been refused the scoring submission since 05:30 (Run:ai login lapsed). After the user's login they submitted `burden-s222-score` (08:26) and `burden-s220-score` (08:31).
- 16 Dec 09:13 stage 222 read (desktop session af482f27): neither swap moves agreement (O not the objective, A .715 against CV .733; N not the network, E .744). Caveat: A generalises worse than ae20 (held-out .39–.47 against .288) and was still moving at step 20,000. Next: ae20 onto C's pipeline one piece at a time.
- 16 Dec 09:13 stage 220 read: X described (no seed-agreement gain, D +.005; T1–FLAIR match −.098, as far as R's); R against CV agrees more (+.041), so not the GPU; CV against C level (+.009); W against CV +.021 (a third of stage 205's +.030 was the GPU).
- 16 Dec 09:45 stage 228 claimed and rules written (desktop session af482f27; the user: "can we do the ablations with shifts and rotations etc.?"): P = the autoencoder's encoder + reconstruction on C's pipeline (stage 222's missing fourth cell), P−J (no moves), P−Q (no residual channel); code batches not ablated (stage 189), export described from checkpoints. Not built.
- 16 Dec 08:40 stage 226 claimed (desktop session d60ac7d7): planted links on stage 225's graph on the per-box codes. The user asked "can we evaluate the causal graph discovery reading of the parcel model?", then chose "Planted links on ADNI". Next free number 227.
- 16 Dec 09:19 stage 226 rules written (08:55) and built (desktop session d60ac7d7). Noise checks on simulated data first (noise226.py, noise226_boot.py, on stage 225's own skeleton): planted box links found .59 at R² .02 and .88 at .04 (s80 .04); false box links .02–.03. Two changes before any ADNI result: the age-only line is pooled over strengths (one chance link in eight crossed 5% per strength), and the bootstrap is replaced by random 80% subsamples (the bootstrap added about one spurious box–cognition link per resample). An embedded link like box 224 → ADAS-13 comes back in at least .70 of subsamples from about R² .06–.10. test_score226.log passes; DRY=1 submit passes. Not submitted: needs the user's OK.
- 16 Dec about 08:50 stage 227 claimed (desktop session 1434213d; the user, after stage 224 under A1: "Use it, drop the 13"): the 2 mm bank's FLAIR half rebuilt from the aligned FLAIRs with the old bank's rows minus the held-back subjects, and stage 223's FLAIR read redone on matched subjects. Rules written about 08:53, before any code or result. Next free number 228.
- 16 Dec 09:00 stage 227: the 1,740 aligned FLAIRs (FLAIR, mask, transform; 5,220 files, 8.9 GB) copied to the cluster's `/nfs/home/nglazman/data/ADNI_flair_on_t1/` (sha256 of every file equal on both machines), T1 links added there (3,480, none broken), the held-back list copied beside them. Data to the cluster only. bank227.py and its stand-in test pass (original FLAIRs recomputed exactly; box Dice rises; each check bites).
- 16 Dec 09:30 stage 223's own stand-in test fails on the PC unless BLAS runs single-threaded (MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1): a .0067 difference in a stand-in readout flips a grid tie. With one thread it passes as on 15 Dec. No file changed; the cluster jobs already pin one thread. Run stand-in tests that way.
- 16 Dec 09:23 stage 226 submitted (desktop session d60ac7d7; the user: "Yes, submit"): checks passed, score226.py and job_s226.sh copied with checksums, `burden-s226` (CPU, 32 cores) running under `wait_s226.sh`.
- 16 Dec 09:55 stage 227 built and tested (desktop session 1434213d): test_bank227 and test_score227 pass (single-threaded BLAS), DRY=1 submit passes. Not submitted: needs the user's OK (one CPU Run:ai job, burden-s227, about 45 minutes).
- 16 Dec 09:58 stage 226 read (desktop session d60ac7d7): G1 passes; R226a s80 .16 (stand-in .04); R226b specific; R226c not seen (box 214 .77 at .16, nearly always through box 224); R226d box 224–ADAS-13 moderate (.62/.92/.32), –FAQ fragile (.36/.65/.25). Stage 225's section 8 row qualified. Reading in `causal/stage226/NOTES.md`.
- 16 Dec 10:10 stage 228 built (desktop session af482f27; the user: "Build it"): warm.py 9a37181e57fe (stage 222 copy + --recon-only with --backbone ae); copy check passes (recipe/A/E exact; P/PJ/PQ train and export; InfoNCE trains nothing in P by a tripled-InfoNCE wrapper, E as control); export check passes; 14 tests; DRY=1 submit passes. Not submitted.
- 16 Dec 10:03 stage 227 submitted with the user's OK ("Submit it"): burden-s227 (09:55) failed at its module check (the image has no SimpleITK; nothing read or written); resubmitted as burden-s227b with PYTHONUSERBASE on /nfs's user site (SimpleITK 2.5.8). G1 passes (24 of 24 original FLAIRs recompute the old rows exactly); 11 of the 13 dropped are in the bank; 1,541 aligned FLAIRs. wait_s227.sh watching.
- 16 Dec 10:17 stage 228 submitted (the user: "Yes, submit"): burden-s228-{p,pj,pq}-s{42,1,2}, all nine running on V100-32GB by 10:20; wait_s228.sh (PID 1217444) submits burden-s228-score after them and reads the rules.
- 16 Dec 10:24 stage 229 claimed (desktop session d60ac7d7; the user: "Yes, write rules", then "also can we review the biomarker edges?"): (A) stage 225's 70% graph with box 214 added; (B) a review of stage 225 A1's biomarker edges at 303 subjects. Writes under `causal/stage229/`.
- 16 Dec 10:44 stage 227 read (desktop session 1434213d): gates pass (24 of 24 original FLAIRs recomputed exactly; box Dice .966 to .973; pass 1 recomputes stage 223 exactly). R227a no different (aligned minus stored FLAIR: MTL +.003, DGM +.005); R227b the T1 bar overstates (MTL +.053, DGM +.064); R227c above (MTL 3 of 3, DGM 2 of 3). Misregistration does not explain FLAIR's shortfall; stage 223's suspension lifted. The aligned bank `adni/bank_n4_96_coreg` stays on the cluster for later use.
- 16 Dec 10:55 stage 230 claimed (desktop session 1434213d; 228 and 229 had gone to session d60ac7d7). The user asked "what else could help us improve the flair DGM own part ?", then said "Write the rules". Rules written about 11:00: on the aligned bank, four label-free reader arms (4 boxes together, 512 boxes, 128 components, acquisition removed from the components) against stage 227's reader, on T1 and FLAIR. R230a: does an arm raise the FLAIR read? R230b: does it close the gap to T1? The margin is set by a null simulation (noise230.py) before the scorer is built. Also described: stage 227's per-measure and per-box alignment change. Not built; next free number 231.
- 16 Dec 10:55 stage 229 rules written (10:40) and built (desktop session d60ac7d7): noise checks on realistic stand-ins first (boxes .75–.90 explained by their parents; part A: one cause gives d ±1.0, a shared cause both found or both lost; part B: the known biomarker order gives backwards arrows at 303 subjects). `test_score229.log` passes; DRY=1 submit passes. Not submitted: needs the user's OK.
- 16 Dec 10:56 stage 229 submitted (desktop session d60ac7d7; the user: "Yes, submit"): checks passed, score229.py and job_s229.sh copied with checksums, `burden-s229` (CPU, 32 cores) running under `wait_s229.sh`.
- 16 Dec 11:33 stage 210 complete: seed 1 exported at 09:54 (held-out top-1 .876, one link, 37 h). All three 64-unit 1 mm seeds are on Run:ai (.825/.876/.918); the spare links ended in seconds and the queue is empty. Next: the 64-unit versions of stages 209 and 207, each with its own rules and the user's OK.
- 16 Dec 11:35 stage 231 claimed (STAGES_CLAIMED.md; next free 232) and its rules written (causal/stage231/NOTES.md), before code, simulation or results: stage 209 at 64 units (C2 stage 150, C1 stage 210, A2 stage 175, A1 stage 180), with stage 209's simulation rerun at 64 units and the 20-unit groups re-read in the same job as a pipeline check (gate A). The user said "yes" to writing the rules after stage 210.
- 16 Dec 11:43 stage 231 built: score231.py cef18113c749 over stage 209's unchanged modules; 8 tests pass; job, submit and wait scripts adapted. The 64-unit simulation waits until the PC is free (stage 230's noise run holds 16 CPUs).
- 16 Dec 11:48 stage 225 A2 (A1's 303 subjects without biomarkers) built, tested and submitted as burden-s225a2 (the user: "okay yes"). Next: A3, RCIT and rank-transformed Fisher z.
- 16 Dec 11:53 stage 225 A2 read: on A1's 303 subjects without biomarkers box 224's links are lost too (seed 1 FAQ only) → A1's loss is power, not the biomarkers explaining the link away.
- 16 Dec 12:04 stage 225 A3 (RCIT and rank Fisher z on the 730 and 303 graphs) built, tested (power table in NOTES) and submitted as burden-s225a3.
- 16 Dec 12:09 stage 233 claimed (desktop session 31465f16; STAGES_CLAIMED.md; next free 234) and its rules written about 12:15 (`causal/stage233/NOTES.md`), before any code or run. The user asked "so what in the world could be causing the low cross-seed stability?", then said "Write the rules". Stage 131's recipe on a fixed random half (560 of 1,121 training subjects; `default_rng(233)`) with seeds 42, 1, 2 on V100s, against stage 220's CV; read on the 431 new subjects with stage 219's scorer: rule N (a_new) and rule F (s), margin .03 from stage 219's null at this design (95th percentiles .029 and .027). Step 10,000 (equal passes per subject) described, read one way only. Not built.
- 16 Dec 12:13 stage 232 rules written (desktop session b2b16421; `causal/stage232/NOTES.md`), after a noise check at n 303 (worlds F, FR, F2, D, N: R232a and R232b separate the explanation from direct links; the composite gains no false edge). Built and stand-in tested 12:15 (score232.py 430e7be60190, docstring fixed after the test; `test_score232.log` passes); `DRY=1` submit passes. Waits for the user's OK to submit `burden-s232` (CPU).
- 16 Dec 12:18 stage 229 read (desktop session b2b16421; `causal/stage229/NOTES.md`, HANDOFF row): box 224's link is shared with box 214 (R229a "neither", R229b "separates"); eight edges and four arrows robust, GFAP → pTau217 fragile; s80_bio .16. Audit after the results (`audit229_exact8.py`): A1's biomarker subgraph reproduced exactly from the 8 × 8 correlations; the colliders at pTau217 come from the biomarkers' own correlations, not the scores; pTau217 → Aβ42/40 and NfL → GFAP by Meek's rule 1; one collider label in rules.txt is a slip.
- 16 Dec 12:18 stage 234 claimed (desktop session ffff046c; STAGES_CLAIMED.md; session 31465f16 claimed 233 seconds before, so the first claim stopped unchanged and this one took 234; next free 235) and its rules written about 12:20 (`causal/stage234/NOTES.md`), before any code or run. The user asked "can we try to combine the parcels at different coarseness levels in some way? e.g. finding features at different scales" and what happened to the per-parcel width (answered: stage 221 A1, no box narrower than 8), then said "Write the rules". A nested pyramid merged from stage 212's 256 boxes on coordinates (64, 16, 4, whole brain); arms W (the box's 128 components), X (box 64 + whole brain 64), P (box 64 + 16 per ancestor), B as the gate; T1 own parts of MTL and DGM ruled (R234a: P − W; R234b: P − X and X − W), FLAIR described; stage 230's bank, folds and readout. Amendment A1 12:25, before any result: R234a's third verdict is "no different" (a smoke run's null intervals are about ±.02, so "no gain" could not be read). Noise check `noise234.py` running on the PC since 12:22 (200 repeats, 5 single-thread workers, about 45 min; PID in `causal/stage234/noise234.pid`). HANDOFF.md had passed 80 KB (80,084 bytes): section 8's rows 200–203 moved verbatim to the top of HANDOFF_verdicts.md's table (HANDOFF.md now 76 KB).
- 16 Dec 12:24 stage 232 submitted as `burden-s232` (CPU) with the user's OK ("Yes, submit"); `wait_s232.sh` copies back the results.
- 16 Dec 12:25 stage 231 simulation read (PC, 12:03–12:24, before any ADNI result): m_G −.0200 (the 64-unit kernel cost, twice stage 209's −.0102), m_P .0083; null verdicts 72/80 clean, P false-positive 5%; power 1.00 for P at .02 and .05 and for G at .05. Next: dry run and submission (CPU Run:ai job) with the user's OK.
- 16 Dec 12:30 stage 231 submitted as burden-s231 (CPU) after the user's "yes"; the dry run passed every check (including stage 209's 14 inputs and stage 210's three exports). wait_s231.sh reads the rules.
- 16 Dec 12:34 stage 231 read (gates I, S, T, A, B pass; gate A reproduces stage 209 exactly; stage 210's subject order confirmed). G at 64 units: C2 −.0130, C1 −.0165, A2 −.0061, A1 −.0055, every seed below 0: RULE G UNRESOLVED at both resolutions (above m_G −.020, below 0). P +.0044: DOES NOT. Reading: described as it comes. W (64 − 20): C1 −.012 [−.019, −.008], C2/A2/A1 about 0; the 1 mm c64 code alone reads the subfields less (.177 against .192). No code adds to FreeSurfer at 64 units; the 20-unit 1 mm-only trace is gone. MTL-cortex gains recur (lead only).
- 16 Dec 12:40 stage 228's training stopped (found by desktop session 81035b23 while answering the user's "could all the jitter, residual and etc. in the pipeline hurt the wider contrastive model vs autoencoder?"): all nine `burden-s228-*` jobs left Run:ai about 11:55 (not in `runai training standard list`; describe says "workload not found"); the cluster logs stop at 11:55–11:56 at steps 3,750–3,900 (P, PJ) and 6,300–7,000 (PQ) of 20,000, with no error; `wait_s228.sh` counted three "not found" polls and exited at 12:08 (gate T, nothing scored). Other jobs in the project were untouched (`burden-s225a3` running). Cause not recorded. Stage 233's rules (about 12:15) still describe 228 as training. A rerun needs the user's OK; `submit_s228.sh` refuses while the partial runs and logs exist.
- 16 Dec 12:53 stage 232 read (desktop session b2b16421): G1 and the exact check from the returned matrices pass; R232a "screen" (21 of 24), R232b "does not appear" (.23/.33/.38) → mixed: the scores screen each other, but one composite does not bring the biomarker–cognition link back. Post hoc (exact): the three tau markers hide the composite's link from each other (own parts r .13–.15, p .012–.025, against .148 needed). Stage 229's row points to it.
- 16 Dec 12:58 stage 232 post hoc (the user: "Yes, check it"; reading written in NOTES at 12:55, before computing): the two tau PET measures merged into one node, exact from the returned matrices, full sample → "merging brings the link back" in 3 of 3 seeds (merged node – composite r .59 given tier 0, .37–.39 given the other biomarkers and 32 boxes; with the ten scores kept it links to ADAS-13). Controls: F and FR 4 of 4, D and N 0 of 4. Subsample robustness not tested.
- 16 Dec 13:20 stage 236 read (desktop session 9d193a28, from desktop session aab5d21a's audit; submitted 13:00 as `burden-s236` (CPU) after the user's "Submit it", ran 13:00–13:12 in one attempt; no subject ID in what came back). Gates G (stage 219 exact), T and P (all 16 pooled a exact) pass; C − CV level. Rule E on the 431 new subjects: 6 of 12 earlier agreement verdicts change (W205 − C, R206 − C and R206 − CV "more" → no difference; D205 − C → less, −.035; stage 222's O → described, A222 agrees less; N → "the network, part of it", +.084), 6 stand (AE − C more +.184; X201, L201, Y202, N205 less; X220 − CV no difference); four sit within .006 of the margin. Rule H: no ruled arm reads 1 (more shared content); every gain is scan-specific; AE − C reads 3, so the rules propose that ae20 stop serving as an agreement target and that section 8's pooled-a rows carry the new-subject values. Described: T196 − C reads 1 (s +.090); on a_new seed pairs span about twice the subject-resampled interval; selection check clear (ae20 val − test +.009 against the arms' +.031). HANDOFF.md now 79,910 bytes.
- 16 Dec 13:26 stage 237 rules written (claimed 13:01, desktop session b2b16421; `causal/stage237/NOTES.md`), after a noise check at n 303 (13:06–13:24). Tests stage 232's merged tau PET graph across its own 100 80% subsamples: R237b (merged node – composite) and R237a (merged node – a score), .70/.50 lines; gates G1 (A1's graphs, stage 232's matrices) and G2 (stage 232's unmerged shares exactly). Not yet submitted.
- 16 Dec 13:38 stage 234 margin and build (desktop session ffff046c; `causal/stage234/NOTES.md`). `noise234.py` finished 13:06: m = .0302 (.03017 rounded up; at the .02 floor the false-positive rate would be .34; the null's W read .088, intervals about .038 wide). Built on the user's "Build it": score234.py 9376b3574e12 over stage 230's subject, fold and gate code and stages 156/179/212/213/223's modules unchanged; `test_score234.log` passes (verdicts; the pyramid on four separate cubes; pcs parity; arm wiring; end to end with B exact; a noise-FLAIR check, added because the stand-in's FLAIR is exactly minus its T1; the checks bite); job, submit and wait scripts from stage 230's; `DRY=1` submit passes 13:37. Waits for the user's OK to submit `burden-s234` (CPU).
- 16 Dec 13:40 HANDOFF.md was at 80,996 bytes after the day's new rows (desktop session ffff046c): section 8's rows 204–206 (uncited by sections 1 and 4) moved verbatim to the top of HANDOFF_verdicts.md's table; HANDOFF.md now 78 KB, its pointers read "below 207" and "stages 207 on".
- 16 Dec 13:38 stage 234 submitted (desktop session ffff046c; the user: "Yes, submit"): `burden-s234` (CPU, 32 cores), running 13:39 (margin 0.0302 in the job's log); `wait_s234.sh` watches it (PID in `causal/stage234/run/wait.pid`).
- 16 Dec 14:00 stage 237: stand-in test passes (TEST SCORE237 PASSES), DRY=1 submit passes every cluster check; waiting for the user's OK to submit burden-s237. Also 13:27–13:54 stage 232 post hoc on the user's questions: box codes vs biomarkers, cognition as a sink, one tau marker (`causal/stage232/NOTES.md`, figures in its run/).
- 16 Dec 14:01 burden-s237 submitted (14:00:57, the user: "Yes, submit"); running from 14:01:36, module check passes. Results come back via `causal/stage237/wait_s237.sh`.
- 16 Dec 14:06 stage 234 read (desktop session ffff046c; `causal/stage234/NOTES.md`): `burden-s234` ran 13:39–13:57; B reproduces stage 227 exactly; no subject ID in the files. R234a adds (MTL, DGM); R234b MTL unresolved, DGM the whole brain carries it. W reads below B by about .02, so against stage 227's reader the own-part gains are MTL +.018, DGM +.042; the middle scales add at most .02 beyond the whole brain. Section 9 gains the trained pyramid. The rules' standing "whole-brain summary beside every box read" waits for the user.
- 16 Dec 14:07 stage 237 read: G1 and G2 pass; R237b robust (1.00/1.00/1.00), R237a robust (.74/.86/.79, ADAS-13 .71/.82/.78). Tau PET links to cognition once its two measures are one node. `causal/stage237/NOTES.md`.
- 16 Dec 14:12 stage 233 built (desktop session 31465f16, after the user's "Build it"; `causal/stage233/NOTES.md`, section "Build"): `warm.py` (stage 220's copy with `--train-rows`, efd1949e6324), `export233.py` (gauge over the listed rows), `score233.py`, job scripts; the half (`half_rows.npy`, 560 of 1,121, seed 233) drawn on the PC, sha256 8ff52593…. Nine rule changes before any run, recorded with reasons; one corrects the rules' "stage 228's runs are training" (they had left Run:ai at about 11:55). On a 64-subject stand-in (no ADNI data): the copy check passes (refusals; unused and every-row runs identical to stage 220's copy; half-listed training reads only the listed rows) and the export check passes (the gauge over the listed rows only; export220 = export233 without the option); 8 tests pass; `DRY=1 submit_s233.sh` passes every cluster check. Not submitted: waiting for the user's OK (three V100 jobs `burden-s233-h-s{42,1,2}`, about 10.5 h each, then the CPU scoring job).
- 16 Dec 14:13 stage 233 submitted (desktop session 31465f16; the user: "Yes, submit"): `submit_s233.sh` passed every check again, copied the code and the half (checksums checked) and submitted `burden-s233-h-s42`, `-s1`, `-s2`. All three running from 14:13 on Tesla V100-SXM2-32GB; each log names "training rows: 560 of 1121" with the half's sha256. `wait_s233.sh` watches them (PID in `causal/stage233/wait.pid`, log `causal/stage233/wait.log`), then submits `burden-s233-score` (CPU) and reads the rules. Results expected about 01:00 on 17 Dec if no job is preempted.
- 16 Dec 14:24 stage 237 post hoc (the user: tau PET and pTau217 both needed? stop conditioning on cognition): the user's fork commit 93aec63 has no sink change (testwisefci = fci; KCI debug line uses an undefined Kz). The sink rule in our PC (`causal/stage237/sink_pc.py`, one line) equals stock PC without sinks and PC without cognition upstream; on stage 232's merged graph it changes no edge (52/52/49). Keep both markers: each keeps its own links given the other; dropping or merging adds stand-in edges. Waiting for the user's decision.
- 16 Dec 14:57 stage 238 claimed and its rules written (per-box code with code batches against stage 213's plain box code; R238a own parts with stage 235's corrected readout, R238b box-to-box redundancy). The raw-component width check proposed with it failed its positive control on the synthetic bank (|C| = 7 reads 10 / 23 / 46 / 94 shared directions at 16 / 32 / 64 / 128 components) and was not claimed.
- 16 Dec 15:01 stage 237 post hoc (the user: anything to do about pTau217/tau PET?): one latent tau does not fit (pTau217 implies twice the PET links to NfL/GFAP); test-wise deletion and more subjects do not help. Plasma markers as readouts (tiers demographics / brain / plasma / cognition, tPC conditioning; `causal/stage237/tiered_pc.py`): box 224 – tau PET edge in 2 of 3 seeds, APOE4 → tau PET in 3; other edges unchanged. Needs a stage with rules first.
- 16 Dec 15:05 stage 221 post hoc: its width rule (score221.box_width, unchanged) reads simulated 32-unit codes with 4, 8 or 16 shared latents "wider than 8" at ADNI's sizes (bounds at width 8 .50–.92), and raw-component counts follow the number of components on the synthetic banks (|C| 7: 10 / 23 / 46 / 94). "No small per-box width" withdrawn (NOTES, §8 row); CLAIMS A1 rests on the same chart rule and needs a positive control.
- 16 Dec 15:18 stage 225 A3 read: rank Fisher z keeps the temporal-horn link (730: box 085, left horn – ADAS-13 in seeds 1, 2; 303: box 224 – FAQ in seeds 42, 2); RCIT finds no box–cognition link in either graph (it recovered 43–57% of monotone planted edges); biomarker chain unchanged.
- 16 Dec 15:24 stage 239 claimed and its rules written (per-box calibrated TwoNN width on stage 218's box codes, with a positive control before any ADNI read; the user: "we need the width to satisfy the theory of yao"). The user also said "yes" to building stage 238.
- 16 Dec 15:28 stage 237 post hoc (the user: what about FCI?): plain FCI = PC's adjacencies (no box–tau edge; tau PET o→ pTau217); FCI with the readout tiers (`causal/stage237/tiered_fci.py`) = tiered PC's skeleton, box 224 – tau PET in seeds 1 and 2. causal-learn's fci_orient_bk turns tiers into tailed arrows (overclaims; honest mark o→).
- 16 Dec 15:40 literature on the seed-agreement and memorisation problem (a desktop session; nothing run, nothing claimed; the user asked what to do about it and to look at other research). Reading: with 1,121 subjects whose T1/FLAIR pairs never overlap with other subjects' views, InfoNCE runs out of work (training loss .02) once subjects are told apart, and it says nothing about how subjects sit relative to each other, so many codes are equally good and the seed picks one (augmentation overlap: Wang et al., ICLR 2022; contrastive SSL as a spectral embedding of the positive-pair graph: Balestriero & LeCun, NeurIPS 2022; with Saunshi et al. 2022 and HaoChen & Ma 2023 from the 13 Dec entry). Memorisation and low agreement are two symptoms of that one cause, which fits stages 201 and 205 (removing memorisation leaves the slack as noise). Training is chaotic: changing one weight by one bit gives nearly the whole run-to-run variance (Summers & Dinneen, ICML 2021), so controlling a source of randomness cannot help. Leads not yet tried here: (1) a fixed, label-free prior kernel that makes similar subjects soft positives (Dufumier et al., ICML 2023, "decoupled uniformity", built for medical images where augmentations miss links between samples; the prior can come from a generative model or image features, e.g. the 64 image PCA scores). Risk: blurring fine own parts, since T196 and stage 204 already bought agreement with anatomy. (2) Seed consensus as in neuroimaging ICA (ICASSO, Himberg et al. 2004; RAICAR, Yang et al. 2008): keep the directions that recur across seeds, with a reproducibility index; no training. First question, also no training: does the seed-specific part carry anatomy (one seed, against the seeds' shared directions, against the three seeds joined, with a 60–64-unit code as the width control)? (3) Weight averaging within a run (EMA: Morales-Brotons et al., TMLR 2024, more consistent predictions and more robust to noisy labels; stage 189 kept checkpoints) and distillation from a seed ensemble (Jiang et al., ICLR 2022: distillation is equivalent to a churn constraint). (4) A wider backbone: wider networks, and networks that generalise rather than memorise, converge to more similar representations (Morcos et al., NeurIPS 2018); N205's halving lowered agreement (−.108 on new subjects); against it, capacity large relative to the data gives run-specific block structure (Nguyen et al., ICLR 2021). `--backbone-scale` is capped at 1 today. (5) Smooth activations: about half ReLU's run-to-run prediction difference in Shamir et al. 2020 (supervised models); the conv backbone runs the default ReLU and `models/multiview_encoder.py` already offers gelu/silu. (6) A shared pretrained start: runs fine-tuned from one checkpoint stay in one basin (Neyshabur et al., NeurIPS 2020; Reed et al. 2022 for SSL), so agreement is then partly by construction. (7) Distinct scans of the same subject as positives (MICLe, Azizi et al. 2021; longitudinal same-subject pairs, Ouyang et al. 2022): visit 2 is preprocessed for 635 subjects (time as a view is after 22 Jan). More subjects: OASIS-3 (1,378 participants, 2,842 MR sessions, FLAIR among the sequences) needs its data use terms and a preprocessing pass. Not remedies: Barlow Twins and VICReg memorise more than BYOL (Meehan et al., NeurIPS 2023); memorisation can help downstream (Wang et al., ICLR 2024), as stage 193 found at 20 units. For the paper: Reizinger et al. (ICML 2025 position) list finite samples and data diversity as open for identifiability theory; Lyu et al. (ICLR 2022) give a finite-sample analysis of shared/private multiview identifiability. Stage 233 (half the subjects) separates the accounts: if agreement falls with fewer subjects, (1), (2) and (7) are the levers; if it is level, look at (4), (5) and (6).
- 16 Dec 15:52 stage 239 build paused before any ADNI read: its calibrated TwoNN cannot invert at small widths (full-scale TwoNN reads view noise below ~8 latents at n = 1,552; per-unit standardizing turns flat units into noise; one latent reads wider than two even with GRIDE at n1 = 32). Across scales GRIDE stops falling near the true width up to ~4 latents. Amendments 15:45 and 15:48 recorded in causal/stage239/NOTES.md; the design waits for the user. Memory: twonn-noise-floor-small-widths.
- 16 Dec 16:00 stage 240 claimed and its rules written (desktop session 9fa814cf; the user: "Write the rules"; `causal/stage240/NOTES.md`; next free 241). No training: do the 2 mm 20-unit C seeds' seed-specific directions carry anatomy? Rule K: does the part of each seed that the other two reproduce (stage 188's shared part) read stage 187's FreeSurfer table and own parts as well as the whole code? Rule J: do the three seeds joined read more than one seed? Both on the 272 held-out subjects. Margins m_K and m_J come from a null simulation at the real design (`noise240.py`) before the scorer is built; gates reproduce stage 205's M for C and stage 187's for the 64-unit codes. Not built; nothing submitted.
- 16 Dec 16:09 stage 238 built (session 774476b4; the user: "yes to 1 and code batches"): box_infonce_cb.py reproduces stage 213's trainer exactly with code batches off; test_box_infonce_cb.py and test_score238.py pass; the toy check was changed at 15:30 from stage 213's retrieval bar to the latents' R² (code batches learn the toy's latents as well as plain batches, memorise less, retrieve strangers more slowly); G1 also checks stage 235's corrected reads. Not submitted: waiting for the user's OK.
- 16 Dec 16:15 stage 238 submitted by 16:14 (the user: "Check and submit"): burden-s238-s42, -s1, -s2 on Run:ai (all on 40 GB A100s; "an A10" first written here was the waiter's clipped line, corrected 16:31); wait_s238.sh submits burden-s238-score when all three are DONE. Stage 239: the user chose the scale-curve redesign ("Scale-curve redesign"); amendment to come before any ADNI read.
- 16 Dec 16:28 stage 239 rule replaced at 16:20 before any ADNI read (the user chose "Scale-curve redesign"): width from the whole GRIDE curve (n1 = 1–256) matched to sine and tanh reference curves, trusted per width by a control read against the other family only, with a fit check. Scratch simulation: widths 1–5 read within 1 in every code against the other family, 6 in 67–88%, 8+ by family. twonn239.py rewritten, test passes; calibration running on the PC; burden-s239 (CPU measure of per-box noise ratios and curves) submitted 16:28.
- 16 Dec 16:31 stage 238: seeds 1 and 2 pre-empted at 16:25:45 (bin packing) and restarted from step 0 on V100s by their job script (partial runs moved aside); seed 42 runs on. Stage 239's calibration finished 16:29 (PC, synthetic).
- 16 Dec 16:35 stage 239 read (16:20 rule): R239 unmeasured, 7% of 256 boxes measured (18 boxes at widths 4–5, weak fits); 169 boxes wider than the trusted range (K 8–12; widths 1–5, or 6, trusted at the boxes' noise ratios .10–.26), 61 fit no reference, 4 off the grid (noise above .32), 4 straddle. No box reads 1–3. HANDOFF row 210 moved verbatim to HANDOFF_verdicts.md at 16:34.
- 16 Dec 16:36 stage 238: seed 42 also pre-empted (16:34:02, bin packing) and restarted from step 0 on a V100; all three seeds on V100s now, training expected to end about 17:35–17:50, then burden-s238-score.
- 16 Dec 17:30 stage 241 claimed and rules written (desktop session a8d51fa3; `causal/stage241/NOTES.md`): the ADNI own parts re-read under three definitions (A stage 156's, N without near-copies, G GLOBAL only) and two reads (alone, and with the base taken out of the features), rules R241a–c on the T1 box; margin from `noise241.py` (synthetic, PC) before the build. Nothing built or run.
- 16 Dec 17:56 stage 240 build, part 1 (desktop session 9fa814cf; the user: "Build it"; `causal/stage240/NOTES.md`). `core240.py` holds the statistic the simulation and the scorer share: resampled R² from multiplicities (equal to `adni_anchors.boot_r2` to 1e-14, 50 times faster) and one cross-fit per representation and view for both tables (equal to two calls to 5e-14). `noise240.py` is calibrated to C on simulated data only: codes at cross-seed .878, own part .651 → .189, s / w .758; measures at whole 172 readable, M .182, and own 44 readable, M .090. The null's pilot (12 draws per scenario) showed that rule K cannot see anatomy one seed holds alone: M takes the seeds' median, and Δ_K stayed at +.005 to +.007 at every N1 strength. Δ_J did respond (own parts +.004 under N0, +.012 to +.024 under N1). Correction 1 (17:45, in the NOTES, before any scorer or result) sets N1's strengths on Δ_J (q = 1 and 6), reads "K keeps, J adds" as seed-specific anatomy, and amends the own-part expectation. `test_core240.py` passes (12 tests). The 200-draw simulation runs on the PC from 17:51 (`sim/run.pid`), sharing the CPUs with another session's scratch job. Row 211 moved to `HANDOFF_verdicts.md` (HANDOFF.md was at 79,973 bytes). Scorer not built; nothing submitted.
- 16 Dec 18:04 stage 239 post hoc (described; the user asked about 1 mm images, /nfs/project/AMIGO and Yao's loss elbow): synthetic, more subjects (2x, 4x, 8x the bank) do not let the curve matching read widths 6+ (family bias, not sample size); AMIGO holds T1+FLAIR for ~3,600 more people (812 new ADNI); the loss elbow already failed on synthetic banks (stages 74, 89: overshoot and seed noise). Nothing submitted.
- 16 Dec 19:01 stage 238 read (scored 18:54, copied 18:59, no IDs): gates pass; R238a MTL no different (+.020, −.004, +.009), DGM no different (−.006, −.021, −.001); R238b no different (redundancy differences −.000 to −.006, m_b .05). Described: 160k plain code reads DGM .03–.05 higher, T1 components .07–.08 higher; DGM no better than the untrained twins; neighbourhood spread loosened to .67 by the end. NOTES, row 238 written.
- 16 Dec 19:31 HANDOFF finding 9 and `paper/CLAIMS.md` A1 corrected (desktop session 5fd737e4; the user asked to "triple check that our conclusions on ADNI not working in the contrastive model sense is correct", then said "Correct them"). Both still said ADNI's width has no plateau or no small width, out of date since stage 150 (read 11 Dec; the rewording proposed then was never made): calibrated at each code's measured noise, 2 mm reads about 15–16 from 32 to 1,024 units, 3 mm about 14 from 256. New caveat: every ADNI TwoNN (stages 107–109, 113, 114, 127, 150) pools 1,016 training-split subjects with 396 held out, and in a synthetic check (`causal/stage150/posthoc150_memo_twonn.py`, note in its NOTES) memorised T1–FLAIR agreement of stage 188's size adds 2–4 with the noise ratio .04–.05; held-out subjects alone are not read. Finding 9's "the method has not run on ADNI" now gives stage 90's width step (rule 1 fails; the chart rule passed at ADNI's size on synthetic codes, failed on box-like codes in stage 221's post hoc, so uncontrolled on ADNI's codes). A1's status FROZEN → DESCRIBED. HANDOFF.md reached 80,134 bytes, so row 212 moved verbatim to HANDOFF_verdicts.md (now 78,892). The check's other readings (memorisation confirmed, stages 188 and 193; "too few subjects" waits on stage 233; per-box codes at or above the FLAIR read, stage 235) were reported to the user; nothing else edited, nothing committed.
- 16 Dec 19:40 stage 240: the null simulation's N0 finished (200 draws, 19:34; `causal/stage240/sim/n0.json`). Margins m_K = m_J = .01 (the floor) on both tables, on held-out and all subjects; every 95th percentile is below it (−Δ_K −.003; Δ_J .006 whole, .008 own). The N0 check passes: "keeps" and "adds nothing" in 100% (whole) and 99.5% (own) of draws. Realism over 200 draws: cross-seed .873, own drop .477, s / w .774, M(W) .185 and .0935 (C .186 and .0935). Recorded in the NOTES. N1 at q = 6 (the check) runs from 19:34, then q = 1; the scorer waits for the N1 check, as the rules require.
- 16 Dec 20:30 figure `figures/t1_vs_flair/` (the user asked for a visualization of how well DGM and MTL are read from FLAIR against T1 images): stage 235's corrected R227b (1,014 people, aligned FLAIR): T1 against FLAIR own-part reads MTL .107 / .053, DGM .144 / .072 (FLAIR half), VENT .182 / .182; whole measures FLAIR 85% / 79% / 97% of T1 (stage 227 raw). Script, PNG, PDF and CSV twin; nothing recomputed.
- 16 Dec 20:30 stage 242 claimed (20:19) and its rules written (`causal/stage242/NOTES.md`; the user: "Write the rules", after the triple check and "Correct them"): on stage 150's fifteen 2 mm codes, rule M compares TwoNN on 20 random 396-subject training sets with the 396 held-out subjects (Δ_M = T_tr − T_ho), rule H the held-out calibrated width with stage 150's pooled one (Δ_H = W_ho − W_pool); gates G (stage 150's numbers reproduced), C (its calibration reproduced), R (held-out calibration readable, rule H only). Margins from the null and power simulation `noise242.py` (synthetic, PC, five widths, from 20:34 at normal priority; two earlier starts, 20:22 and 20:27, were stopped for speed, nothing read from them), recorded before any ADNI read. One CPU Run:ai job only with the user's OK; nothing built or submitted.
- 16 Dec 21:10 stage 242 correction 1 (`causal/stage242/NOTES.md`; before the scorer exists or any ADNI result). The simulation (20:34–20:58, then D = 16 worlds 21:02–21:08; `sim/summary.txt`, `sim/margins.txt`) showed: width by width the rules were weak (rule M's 4 of 5 caught stage 188-sized fingerprints in 0–40% of worlds); the held-out calibration cannot read 32 or 64 units (rise from D 16 to 20 below 1.5), so rule H would have been incomplete; under memorisation W_ho reads at or below the true width and W_pool above it (D 14, phi .15 k 10: 12.37 / 16.64), with no memorisation both read it; Δν (held-out minus training noise ratio) is the plainest signature (null sd .001, +.03 to +.10), described only. Changes: one pooled statistic per rule (S_M over 32–1,024 units; S_H over 128–1,024 where gate R passes, at least 2); cuts one-sided at the null's 5th and 95th percentiles at D 14 and 16 (S_M −1.004 / +1.126, S_H −1.072 / +2.381; the 95th percentile of |S_H| was tried first and replaced at 21:09, before any ADNI read, since the null's S_H is centred at +.38); "H high" quotes the range W_ho–W_pool. Power: rule H high .45–.90 for stage 188-sized memorisation, false calls .05; rule M .10–.90. Scorer not built; nothing submitted.
- 16 Dec 21:30 stage 242 built (the user: "Build the scorer"; the user also asked for a very simple explanation of the stage, given in the chat): `score242.py` (cluster: stage 107's adni_purepy unchanged, per code TwoNN, Levina–Bickel and noise ratio on all, held-out, 20 training subsets and all training subjects), `read242.py` (PC: gates G, C, R, held-out calibration, rules M and H with correction 1's cuts), `job_s242.sh`, `submit_s242.sh`, `wait_s242.sh` (stage 239's pattern), `test_score242.py` (passes; the pooled reading equals AP.code to 1e-12). Build checks: the job on a stand-in cluster tree ends DONE and refuses a rerun; stage 150's 32-unit calibration recomputed here equals its stored one exactly; DRY=1 submit passes (adni_purepy identical on the cluster, all 15 2 mm and 18 3 mm exports present, no job or output yet). Not submitted: one CPU job, 8 cores, about 15–20 minutes, needs the user's OK. HANDOFF.md at 79907 bytes.
- 16 Dec 21:28 HANDOFF.md was at 79,907 bytes after stage 242's build entry, so row 213 (oldest uncited in section 8) moved verbatim to the top of HANDOFF_verdicts.md; pointers now say 214; HANDOFF.md 78465 bytes.
- 16 Dec 21:31 stage 242 submitted at 21:29 (the user: "Submit the job"): `submit_s242.sh` repeated its checks, copied `score242.py` (c2547a0d71c9) and `job_s242.sh` (8cc9408d1d1c) into the cluster's stage242/, submitted `burden-s242` (CPU only, 8 cores) and started `wait_s242.sh`; the job runs on dgx1-b. Results are read with `read242.py` on the PC once `score.json` is back.
- 16 Dec 22:00 stage 242 read: job DONE 21:32 (33 codes; no subject ID in what came back), reader 21:35–21:52. Gates G and C pass; R fails at every width. VERDICT M: training reads wider (S_M +14.68 against +1.126; the simulation's largest +3.51); raw TwoNN at 128–1,024 units 29–32 on training subsets against 14–16 held out; held-out noise ratio .20–.24 against .034–.042. VERDICT H: incomplete: the held-out readings fall below the held-out calibration's 7-latent reading in 3–4 of 4 conditions. Post hoc (`posthoc242_subsets.py`, synthetic): the calibration's even noise at ratio .234 lowers the reading on halves (12 of 12), and ADNI's rises (15 of 15 held out, 15 of 15 pooled in stage 150's files), so the noise model does not fit. By the rules finding 9 and A1 stay unchanged; the reading goes to the user first. HANDOFF.md 79117 bytes.
- 16 Dec 22:29 stage 240 build, part 2. N1 at q = 6 (200 draws, 21:24): the check passes on the held-out subjects ("adds" 94.5% whole, 100% own; needed 80%), so the rules stay on the 272. Caveat recorded: where gate S_J fails, rule J read with J20 is weak (12.5% and 63% under q = 6). N1 at q = 1 (100 draws, described): "adds" 14% and 68%. `sim/margins.json` written 22:24, all margins .01. Built after the margins: `score240.py` (score on the cluster, rules on either machine), `test_score240.py` (11 tests; 23 with test_core240, all pass), `seed_stability.py` (stage 219's, unchanged; batches.py imports it). The cluster keeps panel_check.py (K′'s LooKernel), chart_check.py and pool_check.py in stage90/ (the PC at the study root, byte-identical), so the job's path keeps stage90. The submit check resolves every study module the scorer loads by the job's path: 27 of 29 identical; bank.py and warm.py differ but are off the scorer's path (exempt, printed). `DRY=1 bash causal/stage240/submit_s240.sh` passed every check at 22:28. Nothing submitted; burden-s240 waits for the user's OK.
- 16 Dec 22:38 stage 243 (session 774476b4; the user asked "would 1mm help", then said "let's do it"): rules 21:23 in `causal/stage243/NOTES.md` (R243a FLAIR, R243b T1: the 256 boxes' top 64 components at 1 mm, bank_n4_192, against 2 mm, bank_n4_96, under stage 235's corrected readout, margin .035; gates G1 stage 235's 12 published pass A reads, G2 subjects, G3 stage 190's alignment, G4 eight 1 mm voxels per 2 mm voxel). Amendment A1 21:38: the stand-in test at stage 190's 112 subjects called a null "more" (T1 MTL +.043 [+.012, +.079]; every read negative, the 2 mm ones more so), so the stand-ins now have ADNI's 1,019 subjects; the ADNI rules are unchanged. Built 22:36: `score243.py`, `test_score243.py` (passes: null gaps −.011 to +.001, nothing "more"; planted 1 mm checkerboard T1 DGM +.879 "more", FLAIR −.002; four guards stop the job), `job_s243.sh`, `submit_s243.sh`, `wait_s243.sh`; dry run passes. Submitted 22:36 (one CPU job, `burden-s243`, 32 cores); `wait_s243.sh` copies back score.json, rules.txt and the log after an ID check.
- 16 Dec 22:37 stage 241 noise check done (200 repeats, 5.1 h on the loaded PC): m_ab = m_c = .02 (floor); FP 1% (R241a/b), 0% (R241c); R241c null mean −.014 (width cost), so "closed" cannot rule out a whole-brain gain of about .02–.03 (caveat written in NOTES before any result). Not built.
- 16 Dec 23:04 stage 243 read (`burden-s243` ran 22:36–22:59; score.json, rules.txt and the log came back after the ID check): **no different, 1 mm shows no more of the MTL and DGM own parts than 2 mm in either scan.** Gates pass (G1 12 published stage 235 reads exact; G3 alignment r 1.0000 for both scans, best shift .956/.942; G4 2,326,544 = 8 × 290,818 voxels). Corrected 1 mm minus 2 mm: R243a FLAIR MTL −.000 [−.004, +.003], DGM +.000 [−.004, +.004]; R243b T1 MTL −.007 [−.011, −.003], DGM −.004 [−.009, +.001]; all four "no different" (also at .02 and under the original readout). The same boxes win at both sizes (214; 028, 121); at 256 components every anchor read is lower at both sizes. What follows (fixed beforehand): no reason to build a 1 mm box model. Expectation right; "T1 MTL likeliest to gain" wrong (−.007). Notes: `causal/stage243/NOTES.md` (amendment A1, build, read).
- 16 Dec 23:04 HANDOFF.md passed 80 KB (80,311 bytes) with stage 243's verdict, so row 214 (oldest uncited in section 8) moved verbatim to the top of HANDOFF_verdicts.md; pointers now say 215; HANDOFF.md 79273 bytes.
- 17 Dec 08:04 stage 240 submitted on the user's OK ("okay submit stage 240"): `submit_s240.sh` re-ran every check (tests pass; copied modules unchanged; margins match the simulation; 27 of 29 modules identical on the cluster, bank/warm exempt as off-path; 15 inputs present), copied six files with checksums, submitted `burden-s240` (Running on dgx1-a 08:05); `wait_s240.sh` running (PID in `causal/stage240/run/wait.pid`).
- 17 Dec 08:06 figure `figures/res_1mm_vs_2mm/` (the user, on stage 243: "can you show me the 1mm vs 2mm images. this result doesnt make sense to me"): stage 243's anchor boxes 214, 028, 121 at 1 mm, at 2 mm (the bank's block mean) and 1 mm minus 2 mm, on public brains only (no ADNI scan): MNI152 linear (152 brains averaged; fine detail 4-6% of each box's voxel variance) and templateflow's Colin27 (one person, same 1 mm grid; 11-14%, mostly at tissue edges). Box sizes reproduce the job's (1,170 / 1,222 / 1,271). Within-image variance, not across people; script, PNGs, PDFs and CSV twins.
- 17 Dec 08:19 row 215 (oldest uncited in section 8) moved verbatim to the top of HANDOFF_verdicts.md to make room for stage 244's row; both pointers now say 216 (section 0's still said 214 after 23:04); HANDOFF.md 78645 bytes.
- 17 Dec 08:27 stage 244 claimed (08:12; 243 was taken) and its rules written (the user, after "would fixing memorisation help this issue?" and "okay how do we measure that then?": "Write the rules"): on the 396 held-out subjects of stage 150's 2 mm codes, rule 1 (S_V: the larger single view's TwoNN minus the mean's), rule 2 (S_P: e's participation ratio over even noise's), rule 3 (S_N: neighbour agreement of e in m), cuts from a PC simulation of five disagreement shapes (even, uneven views, few directions, smooth, half) at ADNI's held-out noise ratios. The self-check found that stage 108's generator, sized as stages 150 and 242 size it, measures more noise than asked (.25–.28 for .20–.23 at sigma .75; `sim/convention.txt`), so the worlds were sized to the measured ν instead (08:18, before any result); stage 242's rule H reading stands either way. Simulation 08:18–08:24; correction 1 (08:26, before any ADNI read): rule 3's cut 0, since the even-noise 95th percentile (−.101) called uneven and few-direction noise tied. Cuts S_V ≤ +5.516 / ≥ +8.157, S_P ≤ .870, S_N ≥ 0; gate P passes. Not built, not submitted. HANDOFF.md 79689 bytes.
- 17 Dec 08:32 stage 245 claimed (08:13; 244 went to desktop session 5fd737e4 a minute earlier), rules written 08:15, built and tested (`test_score245.log` passes: null world gates pass with stage 243's stand-in anchor reads exact, 1 mm-only reads −.003 to +.001; planted 1 mm-only T1 DGM +.884 "carries", FLAIR −.002; stops bite). The user, on stage 243: "can you show me the 1mm vs 2mm images. this result doesnt make sense to me", then "yeah let's do that" to the average images, one person's panel kept on the cluster and the per-box shares. `DRY=1 submit_s245.sh` passed every check up to Run:ai (test log; stage 243's score.json and the parcel maps match the cluster's; inputs present; module checksums match), then stopped: Run:ai's token on aicheadnode has expired. Waiting for the user's `runai login`.
- 17 Dec 08:32 HANDOFF.md passed 80 KB with row 245, so row 216 (the oldest uncited in section 8) moved verbatim to the top of HANDOFF_verdicts.md; pointers now say 217; HANDOFF.md 79,834 bytes.
- 17 Dec 08:35 stage 244 built (the user: "Build the scorer"): `score244.py` (cluster: stage 107's adni_purepy for loading, numpy copies of noise244's statistics; per width the held-out statistics, five training sets of 396, the cross-seed size correlation with subjects matched by ID in memory), `read244.py` (PC: gate G against stage 242, rules 1–3 with correction 1's cuts, S_V among the simulated worlds, W_0 / W_pool,0 from noise-free curves), `job_s244.sh`, `submit_s244.sh`, `wait_s244.sh` (stage 242's pattern). `test_score244.log` passes: statistics equal the simulation's exactly; gate G's route equals stage 242's scorer; even noise dv +3.47 / R_N −.114 against smooth 0.00 / +.292. The job on a stand-in tree ends DONE and refuses a rerun. `DRY=1 submit_s244.sh`: adni_purepy identical, then stopped at the Run:ai job list (token expired on aicheadnode, as for stage 245); by ssh, the 15 exports, manifest and anchors are present and nothing of stage 244 is on the cluster. Not submitted; needs the user's OK and `runai login`. HANDOFF.md 79878 bytes.
- 17 Dec stage 241 built (the user: "Build it"): `score241.py`, `test_score241.py` (passes: null calls nothing and closes R241c; planted calls R241a MTL, R241b both, R241c DGM; G1 reproduces stage 235 within 4e-16 on stand-ins), `job_s241.sh`, `submit_s241.sh`, `wait_s241.sh`. Dry run passes every check up to Run:ai, whose login on aicheadnode has expired. Not submitted.
- 17 Dec 08:59 stage 245 submitted after the user logged in to Run:ai ("logged in"): `submit_s245.sh` re-ran every check, copied score245.py (b7ac5a8522b4) and job_s245.sh (e99baf112c4e) into stage245/, submitted `burden-s245` (CPU, 32 cores, 64–128G) and started `wait_s245.sh`.
- 17 Dec 09:00 stage 240 read (`burden-s240` ran 08:04–08:08; aggregates back after the ID check; the PC's reading equals the job's). Gates G1/G2 exact; S_J passes. Both tables, held-out: K keeps (whole Δ_K +.002, own −.002), J adds (Δ_J +.030 [+.017, +.042] and +.030 [+.019, +.041]; margins .01): each seed holds anatomy the others lack. CV replica the same. Described: J > J20 and > the 64-unit codes on whole (+.016), level on own; M(J) .216 against the image's .197 on whole; O alone below zero but above noise; biggest gains on ventricle, cerebellum and global GM/WM volumes. Expected whole 'J adds nothing' (wrong), own 'adds at the margin' (right, 3×). HANDOFF passed 80 KB, so rows 217–218 moved verbatim to HANDOFF_verdicts.md.
- 17 Dec 08:59 stage 241 submitted with the user's OK ("Submit it"): one CPU job, `burden-s241`; running at 09:00 with 1,014 matched subjects; `wait_s241.sh` copies back score.json, rules.txt and the log.
- 17 Dec 08:59 stage 244 submitted after the user's Run:ai login ("Submit after login"): `DRY=1 submit_s244.sh` passed every check, then `submit_s244.sh` copied score244.py (c43d44b30473) and job_s244.sh (31b183a5b041) into stage244/, submitted `burden-s244` (CPU, 8 cores, 16–32G) and started `wait_s244.sh`. The job ended DONE at 08:59:43; copy-back and reading pending. HANDOFF.md 79535 bytes.
- 17 Dec 09:13 stage 244 read (copy-back 09:04, reader 09:04:52–09:07:19; gate G passes). VERDICT 1 not even noise (S_V +1.797; cut +5.516; even noise +6.60, few directions +1.99), VERDICT 2 fewer directions (S_P .515; cut .870), VERDICT 3 not shown (S_N −.032; cut 0): the few-directions world's pattern. Described: T1 reads +1.8 to +2.5 above m, FLAIR −0.3 to +0.7; TwoNN of e about 22, PR(e) about 50 at 128–1,024 units; gain share as the simulation's; the same people disagree most in every seed (size Spearman +.37 to +.52; null about 0). Calibrated with no view noise: held-out W_0 14.0–16.8 (median 15.4 at 128–1,024), pooled W_pool,0 19.1–20.8. Post hoc (`posthoc244_w0_bias.py`, synthetic): W_0 overshoots the true D by 0–1 in smooth worlds, 5–6 in few-direction and half worlds, 9–12 under even noise; a 10-latent few-direction world reads 14.9. Finding 9 and A1 unchanged; the proposal goes to the user. Row 219 moved verbatim to HANDOFF_verdicts.md; pointers now say 220 (they still said 217 after 217–218 moved at 09:00). HANDOFF.md 78855 bytes.
- 17 Dec 09:17 finding 9 and paper/CLAIMS.md A1 corrected (the user: "Apply the proposal", stage 244's rule-1 proposal): ADNI's shared width on the 396 held-out subjects is at most about 15 at 2 mm (raw TwoNN 14.8–15.4; 14.0–16.8, median 15.4, on no-noise curves); the calibration at measured view noise does not fit ADNI's codes (held-out disagreement not even noise, fewer directions, not tied to neighbours) and over-corrects; post hoc the width may be nearer 10; pooled readings add memorised training subjects (19–21 on no-noise curves); stage 150's 15–16 and the 3 mm 14 kept as pooled readings at measured noise. Each marked "Corrected 17 Dec" with the old text; A1 stays DESCRIBED. Nothing committed. HANDOFF.md 79900 bytes.
- 17 Dec 09:23 AMIGO survey (desktop session 9fa814cf; the user: "also look in the AMIGO project folder"; counts only, run on aicheadnode in bash, no IDs kept; FLAIR and T1 type from each NIfTI header's largest voxel side, ≤ 1.6 mm = 3D, ≥ 2.5 mm = thick-slice/2D; a person counts when one session holds both a T1 and a FLAIR). ADNI against our bank (bank_n4_96 manifest, 1,606 people incl. excluded): AMIGO's ADNI_MRI, ADNI2_Baseline and ADNI3 hold 884 people not in it, 140 with a 3D FLAIR (133 in ADNI3; why the bank lacks them is unchecked: possibly its 30-day T1–FLAIR rule) and 742 with thick-slice FLAIRs only. The PC's tables agree: ADNI3/4 are nearly all in the bank; ADNI2/GO's 728 people outside it have 2D FLAIRs only. Other cohorts with T1 + 3D FLAIR: SABRE 769, EPAD 456, PREVENT-AD 232, POPPY 79 (1,536). Thick-slice FLAIR only: PPMI 651, ALFA 564, SABRE 515 more, WMH 60; OASIS-3 here is partial (138 subjects, 97 FLAIR JSONs all 2D), and AMIGO's OASIS folder holds FLAIRs without T1s. UK Biobank is T1 only. Each cohort has GIF/BaMoS/preproc derivatives (not our chain). Non-ADNI cohorts need their own data agreements.
- 17 Dec 09:30 stage 245 read (`burden-s245` ran 08:59–09:20; score.json, rules.txt, avg245.npz and the log came back after the ID check; the one-person panel stays in adni/stage245/one_person/): **R245 T1 DGM carries (.061), T1 MTL no (.032), FLAIR MTL no (−.008), DGM no (.019); what follows (fixed): a trained 1 mm readout is worth proposing, the user decides.** Gates pass (18 stage 243 anchor reads exact; split adds up 3.7e-15). The 1 mm box's top 64 keep 77% of its 2 mm part and 8% of its 1 mm-only part, so stage 243 read 1 mm boxes almost as 2 mm boxes; the 1 mm-only part is a fifth of the person-to-person variance (median .21 T1, .22 FLAIR) and structured (own top 64 .41, white noise .10); no direction smoother in either scan. Open: new information or a copy of the 2 mm part. Figure `figures/res_1mm_vs_2mm/adni_average.png` (aggregates only). Stage 243's notes and row narrowed where they stand (true of 64 components per box).
- 17 Dec 09:28 HANDOFF.md passed 80 KB with row 245's verdict and row 243's narrowing, so row 220 (oldest uncited in section 8; other sessions had moved 217–219) moved verbatim to the top of HANDOFF_verdicts.md; pointers now say 221; HANDOFF.md 79,366 bytes.
- 17 Dec 09:35 stage 246 claimed and its rules written (desktop session 9fa814cf). The user said "let's do step 1" after the AMIGO survey, then answered three questions: the lab's data agreements cover training on SABRE, EPAD, PREVENT-AD and POPPY ("Yes, all four"); preprocessing runs on the cluster; this stage's CPU preprocessing jobs may be submitted without asking each time (training and scoring still need an OK). Arm B = stage 220's recipe on the 1,121 plus ~1,676 AMIGO people with T1 + 3D FLAIR; rules A (a_new), R (s / w), M (FreeSurfer M) against CV, rule J on B; margins from a two-arm simulation on stage 240's generator, next.
- 17 Dec 09:53 stage 247 claimed (09:36; 246 went to desktop session 9fa814cf first), rules written 09:38, built and tested (`test_score247.log` passes: null world together minus 2 mm part −.009 to +.002, no adds; planted T1 DGM +.894 adds, FLAIR +.002; stops bite), submitted (`burden-s247`, CPU; score247.py 4ca904ac3f71, job_s247.sh aaac0094fb19; `wait_s247.sh`). The user: "sure" to reading each box's 2 mm part and 1 mm-only part together, and "i am just also confused in general as to how 1mm can carry less information than 2mm".
- 17 Dec 10:21 stage 247 read (`burden-s247` ran 09:53–10:17; score.json, rules.txt and the log came back after the ID check; gates pass, stage 245's 36 anchor reads exact): **R247 no different in either scan** (together minus the 2 mm part: T1 MTL −.005, DGM −.015 [−.027, −.004]; FLAIR MTL −.015, DGM +.001; against the 128-component width control T1 DGM +.007 [−.014, +.027]); what follows (fixed beforehand): T1's 1 mm-only signal is a copy of what the 2 mm image shows; 2 mm stays; no 1 mm box model. Stage 245's open question is answered: its row and NOTES are marked, and stage 243's NOTES carry stage 247's line.
- 17 Dec 10:30 audit of a Codex review of the repo (desktop session 772b0187; the user pasted Codex's five findings). All five hold as facts; nothing in the repo changed then. (1) Seed agreement: stage 240's null gives its seeds near-linear maps (`memorisation.mixing` plus .3 × fixed harmonics), so a and rule J cannot tell different content from one content curved differently. Scratchpad pilot: seeds with identical content through invertible coupling flows read a_new 1.00 → .56 as the curve grows; at a_new .62–.67 (cross-seed share .86–.88) stage 240's scorer read whole Δ_J +.021 to +.025 ("adds", 4 of 4) and own +.009 to +.016. Found later (10:40): their own parts agree .70–.72 across the views on new subjects, against C's .13–.23, so pure re-encoding does not reproduce C; stage 249 tests it calibrated. Stage 246's simulation uses the same near-linear generator. (2) Normalization: the code-batch rebuild (`warm.py`, `features()` in eval mode) reads TailCode's stored running statistics; stage 131 s42 at 20,000 steps reads held-out top-1 .645 with them and .978 recomputed; across 25 ADNI runs' final checkpoints +.08 to +.40. Exports recompute (stage 73); training's neighbours do not. Stage 248 (session c9201e90) measures it. (3) Regional sampling: replaying stage 238's schedule, 32.3% of subject–box pairs never anchor a batch (16 of 256 boxes per step: about 1.1 anchor turns per subject and box, against about 18 per subject in the whole-brain recipe); by design, so stage 238 tested a small dose. (4) Scanner leak: stage 156's acquisition adjustment (`region_adni.residualized`) uses its own folds (seed 156), so readout training targets saw held rows; core235 fixed only the own-part step. A ridge simulation (1,019 subjects, 42 sites) says it lowers reads (−.006 with strong site content, −.001 without); not in stage 187/240's whole-table readout. Fit it inside the readout's folds in the next regional scorer. (5) Width: TailCode's head is 448 → 100 → N, so codes over 100 units have at most 100 linear directions; TwoNN ~15 and effective ranks 22–31 stand, but stage 150's flatness from 128 to 1,024 units is forced by the head.
- 17 Dec 10:43 stage 249 claimed (10:42; 248 went to session c9201e90 first) and its rules written (desktop session 772b0187; the user: "write the rules for the new stage 240 check"): rule J's margin re-derived under N0R, stage 240's generator with every seed carrying the same directions through its own invertible coupling flow, calibrated blind to Δ_J on C's a_new, cross-seed share, own-part agreement, M, readable counts and Δ_K (largest passing curve taken); power from N1R; stage 240's Δ_J (+.0297 / +.0298) re-read (stands / not shown). PC simulation only. The audit's pilot is copied to `causal/stage249/pilot/`. Adding the row took HANDOFF.md past 80 KB, so row 223 (oldest uncited) moved verbatim to the top of HANDOFF_verdicts.md; pointers now say 224 (but 221); HANDOFF.md 78,756 bytes.
- 17 Dec 11:20 stage 249 built (the user: "Build it"): `noise249.py` (N0R/N1R generator on stage 240's modules, calibration that never builds J, margin, rule J′), `test_noise249.py` (9 fast tests pass: flows invert, G1 on the arrays bitwise for N0 and N1, N0R keeps N0's measures and image, shared directions; G2 passes: stage 240's four modules as committed), `run_noise249.sh` (phases calib, margin, rules, described; margin refuses to start until the calibration's numbers are in NOTES.md). Implementation notes added to NOTES.md before any result. G1 in full (N0 draws 0–2 against stage 240's `n0.json`) running on 3 workers; `sim/after_g1.sh` starts the calibration with 6 workers if G1 and G2 pass. The PC is shared with stage 246's simulation (8 workers, one more phase), stage 248's rebuild check and another session's warm.py check.
- 17 Dec 11:18 stage 249: G1 in full failed as written on round-off alone (N0 draws 0–2's realism and anatomy numbers within 1.0e-15 of stage 240's `n0.json`; codes, measures and image bitwise), so the chained start refused the calibration at 11:16. Correction 1 in NOTES.md (before any calibration result): G1's scores within 1e-12, arrays bitwise; it passes. Calibration started 11:17 with 6 workers (step 1: 240 codes draws at about 60 s each).
- 17 Dec 11:50 stage 246 (desktop session 9fa814cf; the user: "meanwhile build the training job and scorer"):
  - **Correction 2 (11:25).** AMIGO's ADNI3 files, raw and source, carry no usable orientation: an identity qform about 400 mm from the template, and no sform. Every ADNI3 scan failed registration, so all six chain shards stopped early. The ADNI people now come from `ADNI_MRI`: 1,635 people, 99 ADNI, 36 fewer than before. The selection reran at 11:32 and the chain restarted at 11:35.
  - **Gate P** was defined on ADNI3 files. Its new source of files is pending the user.
  - **Simulation.** The null and both checks are done: m_A .0685, m_s .0673, m_R .0857, m_M .01 on both tables. Check M passes (100%). Check R fails (24%), so rule R must be redesigned before any submission.
  - **Built:** `job_train246.sh`, `score246.py` (15 tests), `job_s246_score.sh`, `wait_s246.sh` and `submit_s246.sh` (dry run passes except the pending items). Nothing was submitted.
- 17 Dec 12:10 stage 246, correction 3 (the user's answers):
  - **Rule R is described only.** The user chose this ("R described only") over adding two seeds per arm.
  - **Gate P** reads 20 drawn bank training people's stored visit-1 scans, from the PC's `/data/natalia/longitudinal/visit1`. The user said "Yes, copy them" to copying their 40 raw NIfTIs to `adni/stage246/gate_p_raw` on the cluster.
  - **What runs it:** `gatep246.sh` (PID in `causal/stage246/pre/gatep.pid`). It waits for `pre246.sh`'s bank, then runs the draw on the cluster, the copy, the chain, and the bank plus gates.
  - **Code:** `extra246.py` f77cbff9989d and `score246.py` 0efe13b2a620. 32 tests pass.
- 17 Dec 12:15 stage 246: the user OK'd training: "Yes, once checks pass". The three V100 jobs go once these all hold: the margins file matches, the copy and export checks pass, gates P and E pass, gate E's pair is recorded, and the final dry run passes. Scoring needs its own OK.
- 17 Dec 13:05 stage 248 (session c9201e90, started by desktop session 772b0187 for the normalization issue of the Codex review audit): claimed 10:28, rules written 10:40, amendment A1 11:25 (the stand-in's GPU export missed G2 on cuDNN's TF32 convolutions; A1 gates A100 exports on stored statistics and neighbours only), built and tested (`test_overlap248.log`, 36 of 36; training's own rebuild neighbours reproduced row for row), submitted 11:46 on the user's "Submit it" (`burden-s248`, CPU; overlap248.py 5801877854e0, job_s248.sh b786ea7beba1; `wait_s248.sh`), read 13:05 (ran 11:46–12:49; score.json, rules.txt and the log came back after the ID check; gates pass): **R248a partly different** (O .71–.81 against gauge noise .935–.968) and **R248b near** (K 16–19 against 16). What follows (fixed beforehand): described; the training arm is the user's choice. Part C, synthetic (PC, described): stage 97's ten runs read O .48–.68, K 20–33, so the paper's code batches were built in the stored gauge too.
- 17 Dec 12:57 stage 249: calibration done 12:23 with no passing pair (step 1: no setting meets a_new, cross-seed share, own_train and own_new together; along γ, a_new falls below .628 before own_new reaches .10). Written fallback taken: γ .75, fingerprint .18, noise .05, κ 1, so the reading will carry "with an uncalibrated null". A declared codes-only probe below the grid's noise floor meets a_new, own_train and own_new but lifts the cross-seed share to .92–.94, so the grid was not extended. Near-miss settings (γ .5, γ 1, the probe's) added as described before any margin result. Margin (N0R 200), power (N1R 100), reading and described draws chained from 12:56 on 8 workers (`causal/stage249/sim/chain.sh`).
- 17 Dec 12:58 HANDOFF.md passed 80 KB (80,227 bytes) after stage 249's row update, so row 224 (oldest uncited) moved verbatim to the top of HANDOFF_verdicts.md; pointers now say 225 (but 221).
- 17 Dec 13:01 stage 252 (session 1ffe2e43, started by desktop session 6abc8f08): claimed, rules written (`causal/stage252/NOTES.md`). A screen of three public pretrained 3D networks, frozen, read through stage 212's boxes. Checked first: ADNI is absent from OpenMind (796 of 800 source datasets by title, authors, references and funding; the other four by file names), while 3D-Neuro-SimCLR, stage 211's proposed next model, was pretrained on 3,028 ADNI patients and is not used. Nothing built or submitted yet.
- 17 Dec 13:10 stage 251 (desktop session 6abc8f08, after its evaluation of the repo, results and evals): claimed 12:59, rules written 13:05 (`causal/stage251/NOTES.md`; the user: "Write the rules"). Does the loss or the network carry ae512's held-out anatomy lead over c512 (+.059 whole, +.066 own)? E512 (InfoNCE) and P512 (reconstruction) on the autoencoder's encoder at 512 units, on C's pipeline, three seeds each; Δ_net, Δ_loss and Δ_pipe add up to the gap. Both arms run stage 228's trainer copy (9a37181e57fe) unchanged. Nothing built or submitted.
- 17 Dec 13:08 HANDOFF.md would pass 80 KB with stage 253's row, so row 225 (oldest uncited in section 8) moved verbatim to the top of HANDOFF_verdicts.md; pointers now say 226; HANDOFF.md 78,571 bytes.
- 17 Dec 13:08 stage 253 claimed (13:06; 252 went to desktop session 6abc8f08 first) and its rules written from 13:10 (session c9201e90; the user: "Set it up" to "Set up the training arm that rebuilds batches in the recomputed gauge?", after stage 248's reading): arm G, stage 220's recipe with every code-batch rebuild coded in the recomputed gauge, seeds 42, 1, 2 on V100s, against CV; rule A (a_new) and rule M (stage 240's M, both tables) with stage 246's simulated margins; gates G, T, R (40 recomputed rebuilds per log) and L. Nothing built or submitted yet.
- 17 Dec 14:15 stage 251 built (desktop session 6abc8f08; the user: "Build it"): `job_train.sh`, `export_twin251.py`, `score251.py` + `test_score251.py` (20 pass), `submit_s251.sh`, `wait_s251.sh`, `job_s251_score.sh`. Both arms use stage 228's trainer copy and export unchanged, in place. `check251.txt` (both arms at 512 units on the stand-in bank; P512 trains nothing through the InfoNCE) and `check_export251.txt` (the export path end to end) pass; the dry run passes every cluster check. Not submitted: needs the user's OK.
- 17 Dec 14:25 stage 246: chain done 13:41 (3,270 scans, no failure). Bank step `-r2` failed: the image has no SimpleITK. Both bank steps now use the /nfs user site (2.5.8), as stage 227 did; `-r3` running since 13:48. Copy check and export check pass. Mfine described (rule M whole "more" 5/100, own 48/100). `submit_s246.sh` now requires check M only, since correction 3 made R described.
- 17 Dec 14:26 stage 251 submitted 14:20 (desktop session 6abc8f08; the user: "Submit them"): `burden-s251-{e,p}-s{42,1,2}`, all running on V100-32GB, about 1.85 s/step (done about 01:00–02:00 on 18 Dec). `wait_s251.sh` (PID 2045863) submits `burden-s251-score` afterwards and writes `causal/stage251/rules.txt`.
- 17 Dec 14:55 stage 246: extra bank built 14:49. 1,635 people, 1,565 kept: ADNI 98, SABRE 722, EPAD 448, PREVENT-AD 230, POPPY 67. All 70 drops are T1/FLAIR mask Dice < .90. Gate E passes; its pair is in `score246.GATE_E` (3e6203b7446d) and NOTES; 32 tests pass. Gate P driver submitted its draw 14:52.
- 17 Dec 15:30 stage 250 (session 097eb1a4, started by desktop session 6abc8f08 after its evaluation of the paper's claims): claimed 12:51, rules written about 13:00 (`causal/stage250/NOTES.md`), built, tested and dry-run by 14:33, nothing submitted. A control for claim C4: the frozen recipe at 8 units on 20,000 synthetic training subjects in place of 2,000, seeds 6–15, paired with stage 76 B. No such arm existed: every synthetic bank on both machines holds 2,000 training subjects. Size check in S16's simulation: on a fixed 20,000 the code is complete in 3 of 3 (0 of 3 on 2,000). The generator, with the cluster's copy of `bank.py`, gives nine of the main bank's stored subjects back exactly. Waits for the user's OK: `burden-s250-bank` (CPU), then `burden-s250-a` and `-b` (A100). C4's draft wordings for each outcome are in the notes; `paper/CLAIMS.md` is unchanged.
- 17 Dec 15:25 stage 246: **gate P fails by its rule**. 19 of 20 reached its bank; one person was lost to QC (T1/FLAIR Dice .877 here vs .953 in the bank). On the 19: own-best 19/19 in both views, medians T1 .971 and FLAIR .977. Two FLAIRs agree at only .57/.59: not mirrored, and neither version unusual; one is partly a 4 mm offset. Most of the shortfall is the routes' separate template alignment. Training is not submitted; the user's decision is pending.
- 17 Dec 15:45 stage 252 (session 1ffe2e43) built, not submitted: scorer, tests, job and submit scripts in `causal/stage252/`. Margin .05 kept (120 simulated runs, no null pass). Stand-in tests pass, including a network that hands T1 on unchanged (reads the bar's .206/.204 as .206/.201, no pass). Dry run: the cluster side is ready; the PC still lacks the exported pretrained weights (`nets252.py export`), so it is not clean yet.
- 17 Dec 15:42 stage 246: correction 4 (about 15:30; the user: "Correct and submit"): people lost to QC are counted and no longer fail gate P. `extra246.py` 4a3cecda7629; 33 tests pass. The gates were recomputed on the cluster (15:36): P passes (19 of 20 compared, 1 lost to QC, own-best 19/19, medians .971/.977), E passes. The final dry run passed. **Submitted 15:40: `burden-s246-b-s42`, `-s1`, `-s2`** (V100; not on the A100s or h1–h3). `wait_s246.sh train` is watching. Scoring needs the user's OK.
- 17 Dec 15:50 stage 252 (session 1ffe2e43): the real networks are exported (`/data/natalia/dino/stage252_networks`) and checked: the rebuilt ResEnc-L encoder equals the official code exactly, and the place check passes on all five. The dry run is clean. One test limit on float16 rounding was replaced by a better one (NOTES.md). Not submitted; it needs the user's OK.
- 17 Dec 15:50 stage 252 submitted with the user's OK ("Submit it"): `burden-s252`, one V100; `wait_s252.sh` copies back score.json, rules.txt and the log. Gates G4, G3 and G1 had passed by 15:53.
- 17 Dec 15:58 stage 250: the user's OK about 15:46 ("Submit it"). `burden-s250-bank` built `bank_causal_nofield_fixedpos_n20k` (20,000 training subjects, 42 GB, cluster only) in 4 minutes; gates G1–G4 pass, G1 with zero difference in the container. `burden-s250-a` (seeds 6–10) and `burden-s250-b` (11–15) submitted 15:56 and queued: every A100 is in use. `causal/stage250/wait.sh train` runs on the PC (PID in `causal/stage250/logs/wait_train.pid`), copies the codes back and scores them.
- 17 Dec 16:27 stage 246: all three B jobs started on V100-32GB. Each trainer log names exactly gate E's pair (1565 rows, sha256 6e02663d…, 1121 + 1565 = 2686 rows, order seed 246). Step ~1,100 at 16:22, so ~28 h. The user asked for an A100 copy on CREATE. CREATE refuses the SSH key until the user completes MFA in the ARC portal, so nothing is built or copied yet.
- 17 Dec 16:28 stage 246, A100 copy on CREATE: the user authenticated and SSH works. Every CREATE GPU node (A100 40/80 GB, H200, L40S, B200) has been draining since 10:15 today ("slurm_drain"), with 427 GPU jobs pending and 19 running. The e-Research blog posts no notice and the drain's end is unknown. A copy beats the V100 runs (due about 20:00 18 Dec) only if it starts by about 01:00–05:00 tonight. Nothing built, copied or submitted; the user is asked.
- 17 Dec 16:31 stage 246: the user confirmed CREATE is down ("its down zont worry"). No A100 copy. Stage 246 runs only as the three Run:ai V100 jobs; the rules stay as written.
- 17 Dec 16:35 stage 246: the user asked about an A100 copy on Run:ai. For this recipe the A100 is only about 10% faster (stage 131's A100 seeds 1.59–1.71 s/step; stage 220's V100 replica 1.79–1.88). A copy started now would finish about 2 h before the V100 runs (due about 18:00 18 Dec) and would have to be read against C. The V100 runs reach step 20,000, the step the rules read, at about 02:00 tonight. The user is asked: early read, or the copy anyway. Nothing submitted.
- 17 Dec 16:42 stage 246: early read at step 20,000 (the user: "Read step 20k early"; written in NOTES before any result; no rule changes). `early246.sh` (PC, `pre/early.pid`) waits for all three B logs to pass step 20,500 (about 02:30 18 Dec), then runs the CPU export job `burden-s246-early` (`job_early246.sh`). It scores only if `pre/early_score_ok` holds the user's OK, writing to `adni/stage246/early/`. The end-of-training export is compared with the frozen early copies.
- 17 Dec 16:42 stage 246: the user OK'd overnight scoring of the early read ("Yes, score overnight"), recorded in `pre/early_score_ok`. `early246.sh` scores after the step-20k export (about 03:00).
- 17 Dec 16:55 stage 249 read (desktop session 772b0187; the chain ran 12:56–16:51 as written; gates pass). **Rule J′ stands on both tables, with an uncalibrated null:** held-out Δ_J +.0297 [+.0174, +.0423] against m_J′ .0161 (whole) and +.0298 [+.0191, +.0408] against .0143 (own); N1R power 100% / 99%. Described: the real Δ_J lies above the 95th percentile at all four near-miss settings, but the margin rises with the curve (whole .0116 at γ .5 up to .0221 at γ 1, which is curved past C's a_new); curves alone (no fingerprint, no noise) read a_new .90–.93; real Δ_K lies below N0R's 2.5th percentile; s / w .841 against C's .768. Stage 240's reading stands; open are the flow family and scan-specific content (next: the scanner-content check the user OK'd "after 249").
- 17 Dec 16:59 stage 254 claimed (16:38) and its rules written (desktop session 28783079; `causal/stage254/NOTES.md`). The user asked whether stage 234's multi-level idea can work, then asked to re-evaluate its implementation, then said "Write the rules". Found on made-up data (`causal/stage254/pilot/`): the readout shared since stage 212 (`crop_gate.GRID`) picks its smallest gamma and largest alpha in every 64-feature fit and charges .020 for 64 useless features (.007 on a wider grid); one box, on one side of the brain, has to read both sides' measures. R254a: does the old reader understate the MTL, DGM and VENT own parts; R254b: with it repaired, do the 64-, 16- and 4-parcels add to the box and the whole brain. Pilot: null −.001, a planted gain of about .03 called in 11 of 12. Nothing built or run on ADNI. Stage 226's row moved to `HANDOFF_verdicts.md`. Also noted: stage 241's results came back 17 Dec 10:35 (`causal/stage241/run/rules.txt`), and its row still says pending; left for its session.
- 17 Dec 17:20 stage 255 claimed (16:58) and rules written (desktop session 772b0187; the user: "Yes, after 249", then "Write them now"): the scanner-content check after stage 249. Rule S re-reads stage 240's Δ_J with acquisition removed from codes and targets inside each readout fold (the audit's item 4 form); rule A runs stage 106's audit on each C seed's own part. Margins fixed from stage 249's N0R draws before anything was built (m_J′ .0161 / .0143; ratio margins .094 / .164). Also corrected stage 249's reading at 17:10: stage 240's targets are adjusted for log ICV only, not for acquisition (first written as "outside the readout's folds"). Nothing built or submitted.
- 17 Dec 17:11 stage 254's noise check started on the PC (desktop session 28783079; the user: "Start the check"): reader N in `core254.py` (tests pass; held to the old settings it equals core235 within 2.5e-14), 150 made-up repeats on 8 CPUs, about 1 h 45 min. Nothing built or run on ADNI.
- 17 Dec 17:15 stage 252 read (session 1ffe2e43): gates pass; MAE reads MTL better (.162), SimCLR MTL (.173) and DGM (.191), against T1's .100 and .140; anatomix neither. Two-view training from them can be proposed; the user decides. Left: read `causal/stage252/reach252.json` (a made-up-data check of how far the networks see beyond a box), started on the PC.
- 17 Dec about 18:30 stage 255 built (desktop session 772b0187; the user: "Build it"): `core255.py` (the in-fold adjusted readout, rule A), `score255.py` (cluster scorer and rules), `test_score255.py` (13 fast tests pass; check P and its A_none-only calibration pilot built, not run). Implementation notes in NOTES (G1 also checks M(S); A_fold added as a described arm; check P read through rule S). Left: run check P on the PC, write job/submit/wait scripts. Nothing submitted.
- 17 Dec 18:32 HANDOFF.md near 80 KB (desktop session 772b0187, before updating stage 255's row): section 8's oldest row that sections 1 and 4 do not cite, stage 227's, moved verbatim to the top of `HANDOFF_verdicts.md`'s table; pointers now "below 228 (but 221)" and "Rows for stages 221 and 228 on".
- 17 Dec 18:42 stage 256 (session 1ffe2e43): claimed, rules written (`causal/stage256/NOTES.md`; the user: "Write the rules", then "once you have built and prepared the run, submit it"). A two-view code on SimCLR's frozen features, after stage 252. Stage 252's check on made-up scans was read first (`causal/stage252/reach252.json`): at 4 mm the left MTL box reads nothing of the right side, so its MTL gain is not reach; at 8 mm SimCLR does read the other side from the DGM boxes.
- 17 Dec 18:58 stage 255 check P passes (desktop session 772b0187; `sim/checkp.json`): levels set first by an A_none-only pilot (ρ_z .23, ρ_h .035: M(W) about .19, Δ_J about .03); P1 (scanner gain) reads "not shown" in 20 of 20 after removal (whole Δ_J +.028 unadjusted, +.018 targets only, +.011 both), P2 (anatomy gain) "stands" in 20 of 20 (+.034 → +.033). Described: removing labels from targets alone takes off only about 40% of a pure scanner gain. `job_s255.sh`, `submit_s255.sh`, `wait_s255.sh`, `run255.sh` written. Nothing submitted.
- 17 Dec 18:57 stage 255 dry run passes (`DRY=1 submit_s255.sh`; read-only): tests and check P pass, 32 of 34 study modules byte-identical on the cluster (bank.py, warm.py exempt as in stage 240), 12 inputs present, no burden-s255 job, Run:ai logged in. Waiting for the user's OK to submit.
- 17 Dec 19:28 stage 255 submitted on the user's "Submit it" (desktop session 772b0187; given in this session: an approval relayed from another session at about 19:15 was not acted on): `burden-s255`, CPU 16 cores; copied score255.py 19ada0c20d16, core255.py be4e958cbb87, job_s255.sh e8b063790da5; `wait_s255.sh` watching (`causal/stage255/run/wait.pid`).
- 17 Dec 19:40 HANDOFF.md near 80 KB again (desktop session 772b0187, before writing stage 255's verdict): stage 228's row (uncited by sections 1 and 4) moved verbatim to the top of `HANDOFF_verdicts.md`'s table; pointers now "below 229 (but 221)" and "Rows for stages 221 and 229 on".
- 17 Dec 19:45 stage 255 read (desktop session 772b0187; the job ran 19:28–19:34; gates pass, G1 exact; the PC's re-read equals the job's). **Rule S stands on both tables, with an uncalibrated null:** with acquisition removed from codes and targets inside each readout fold, held-out Δ_J +.0230 [+.0134, +.0336] (whole, against .0161) and +.0259 [+.0143, +.0360] (own, against .0143). **Rule A: each seed's own part carries site, T1 protocol and ADNI4 above the shuffles, but less than the shared part** (site .038 against S .064, chance .023; the labels predict ≤1% of O's variance). Described: the removal takes about a quarter off Δ_J (−.0069 whole against the in-fold arm); 27% of readout subjects sit at pooled small sites (check P's world: 16%), so some site content may remain; scan quality untested. Stage 249's notes and row point to this.
- 17 Dec 19:44 stage 254's noise check done (desktop session 28783079): margins .02 (R254a) and .02 (R254b), both floors; "no gain of m" in 180 of 180 null groups, "the middle scales add" in 85 of 90 planted groups (gain +.029). The scorer is not built; nothing run on ADNI.
- 17 Dec 19:54 stage 253 built (session c9201e90): copy check passes (default run identical to stage 220's copy; recomputed-gauge neighbours equal the export procedure's in 64 of 64 rows), export check passes after three fixes to the check script itself (basic-regex count, stage 187 path, `python -` shadowing by the study root's older recon_check.py), dry run passes. Nothing submitted; waiting for the user's OK.
- 17 Dec 20:06 stage 253 submitted on the user's "Submit it" (session c9201e90) at 19:56: burden-s253-g-s42, -s1, -s2 running on V100s; first rebuild-gauge lines over 1,121 subjects in all three; ~2.6 s/step, about 15 h; wait_s253.sh (wait.pid) submits burden-s253-score when two seeds are done.
- 17 Dec 20:11 stage 256 built, tested and submitted on the user's "once you have built and prepared the run, submit it" (session 1ffe2e43): `burden-s256`, 1 GPU of any type; copied score256.py 11c08e8e4a10, heads256.py 42bdd39df75f, job_s256.sh 2deec5dd9160; `wait_s256.sh` watching (`causal/stage256/run/wait.pid`). A trial on made-up scans picked one linear map per box as the head before any ADNI code (held-back loss 1.72 against 2.29 shared, 2.91 two-layer; `causal/stage256/pilot/`). Found there: with units to spare, two-view training keeps part of what only T1 shows, so untrained heads were added as a described floor; rule R256 is unchanged.
- 17 Dec 20:17 stage 254 built (desktop session 28783079; the user: "Build it"): `score254.py` (cluster scorer and rules), `test_score254.py` (passes: planted and null worlds at n = 1,014, every gate, end to end at n = 109), job, submit and wait scripts. Dry run passes. Nothing submitted; about 1 to 1.5 h on 32 CPU cores once the user gives the OK.
- 17 Dec 20:30 stage 254 submitted 20:24 with the user's OK (desktop session 28783079; "Submit it"): `burden-s254`, CPU 32 cores, running on dgxa100-d; gate G2 passed (stage 234's reads within 4.4e-16). `wait_s254.sh` (`causal/stage254/run/wait.pid`) copies back score.json, rules.txt and the log; due about 21:30 to 22:00.
- 17 Dec 21:22 stage 254 read (desktop session 28783079; `burden-s254` ran 20:24–21:16; gates pass; verdicts recomputed separately). **R254a: the old readout understates in MTL (+.054), DGM (+.035) and VENT (+.192). R254b: the middle scales add in DGM (+.029), not in MTL or VENT; the pyramid is reopened.** Described: the DGM gain is all caudate, which no single box holds more than a third of (`caudate254.py`), so it may be rejoining a cut-up structure. The repaired reader's gamma sits at its grid's end in most fits. For session 1ffe2e43: stages 252 and 256 use the old readout as their bar (T1 box MTL .100 there, .160 under the repaired reader on stage 227's subjects).
- 17 Dec 21:27 HANDOFF.md near 80 KB (desktop session 28783079, before claiming stage 257): stage 229's row (uncited by sections 1 and 4) moved verbatim to the top of `HANDOFF_verdicts.md`'s table; pointers now "below 230 (but 221)" and "Rows for stages 221 and 230 on".
- 17 Dec 22:25 stage 257 claimed (21:27) and rules written (desktop session 28783079; the user: "Write the rules"; `causal/stage257/NOTES.md`): 18 verdicts of stages 218/235, 227, 241, 247 and 252 read again, each by its own rule and margin, with stage 254's repaired reader on a wider gamma grid (to .3). Pilot on made-up data (`causal/stage257/pilot/`): margins stay; the old reader favoured 32-unit codes over 64 components that hold the same by .009 to .012. Stage 252's network features were never saved, so one GPU job must make them again. Stage 256 is left to session 1ffe2e43. Nothing built or submitted.
- 17 Dec 22:28 stage 248 corrected, stage 258 claimed (desktop session 25b1445a, after checking two claims of a Codex review; the user: "Correct and measure"). Correction 1 to stage 248: R248b's K, a median of 31 ranks, is set by the kept neighbours once a subject keeps 16 or more of its 31 (at least 97.9% of subjects at every ADNI checkpoint), so "near" followed from R248a's overlaps and says nothing about where the swapped-in subjects sat. Withdrawn where it stands in stage 248's notes, section 8's row and stage 253's notes (background, and the reason behind its expectation; no stage 253 result exists). R248a stands. Also checked: the review's top-1 swing (13.9% to 98.3%, identical weights) is stage 248's CV seed 42 at step 6,000; ADNI exports recompute the gauge. Stage 258 (claimed 22:24) measures the swapped-in subjects' ranks; rules next.
- 17 Dec 22:40 stage 258 rules written (22:30) and built (desktop session 25b1445a): `swap258.py` on stage 248's `overlap248.py`, stand-in test 36 of 36 (stage 248's figures reproduced exactly; planted swaps read back while stage 248's K reads 16 for near and far alike), dry run passes. C (synthetic, described): the stored gauge's swapped-in subjects sat at median rank 49–68 (gauge noise 32–33), 1.08–1.13 times the 31st's distance. The ADNI job (`burden-s258`, CPU, under an hour) waits for the user's OK.
- 17 Dec 22:45 stage 258 submitted 22:42 on the user's "Submit it" (desktop session 25b1445a): `burden-s258`, CPU 32 cores, running (torch 2.3.1, 33 checkpoints, 1,121 training subjects); `wait_s258.sh` (`causal/stage258/run/wait.pid`) copies back score.json, rules.txt and the log; due about 23:40.
- 17 Dec 23:39 stage 258 read (desktop session 25b1445a; `burden-s258` ran 22:42–23:33; G0 passes, stage 248's figures exact; the verdict recomputed from score.json agrees). **R258 near:** the swapped-in subjects sat at median rank 41–48 (nine in ten within 64–94), 1.035–1.051 times the 31st's distance; gauge noise swaps at 33, training's drift at 40–55. Stage 248's withdrawn "just beyond" holds as measured; noted in stage 248's correction 1, section 8's rows 248 and 258, and stage 253's notes.
- 17 Dec 23:41 stage 256 read (session 1ffe2e43; `burden-s256` waited for CPU cores 20:10–22:15 and ran 22:15–23:29 on one V100; gates pass; `read256.py` recomputes the same verdict). **R256 with the old readout: MTL kept, 3 of 3 seeds** (code .179–.183; +.064 to +.069 over stage 218's codes, +.079 to +.083 over the T1 components, every interval above zero); **DGM not kept, 0 of 3** (.159–.164; +.018 to +.024 over the T1 components, intervals reach zero). Described: the gain is the features', not the two-view training's (code − its input features MTL +.003 to +.007, DGM −.051 to −.056; untrained heads read MTL .148–.161; the same head and loss on the box's voxels .034–.038, against the expectation "about stage 218's"). The FLAIR side reads MTL .104–.108, so much of what is kept is T1's own (the limit written 19:34). Heads that saw the scored people read no better (within .009). The log's line "stops on a check" is a false match of `job_s256.sh` on the heads' `stopped` keys; no gate stopped. **Not quoted until read again with the repaired readout** (the limit written 18:42; stage 254's R254a): stage 257's reader W on every side, rule and margin unchanged, fixed in `causal/stage256/NOTES.md` at 23:40 before any such read; one CPU job, not built, needs the user's OK. For session 28783079: `adni/stage256/simclr_box_features.npz` on the cluster holds SimCLR's 4 mm channel averages per box (T1 and FLAIR, 1,552 people in bank order, half precision), and `heads_s{42,1,2}.pt` the heads.
- 18 Dec 00:24 stage 257 built and tested, not submitted (desktop session 28783079; the user: "Build it"; `causal/stage257/NOTES.md`, "The build"): `core257.py` (reader W), `score257.py` (`codes` V1–V4, `fine` V5, `nets` V6; each old rule runs as its own stage's code), `nets257.py` (GPU: stage 252's networks again, components saved on the cluster), job, submit and wait scripts taking `a`, `net` or `b`. Stand-in test, five parts, all pass: stage 235's, 247's and 252's stand-in reads reproduced (exactly, 6.5e-16, 9.0e-10); what holds the same at equal width stands; a curve only W reads "changes clearly"; content at the grid's edge is "grid-limited"; every gate stops its part with no reads. Made-up finding: 32-unit codes that hold what 64 T1 components hold are called better by O (+.03) and no different by W. Three amendments before any ADNI result (A1: grid-limited needs four readable measures; A2: three reports; A3: the "same" test at equal width). `DRY=1 submit_s257.sh a` and `net` pass on the cluster (read-only); `b` waits for `net`. For session 1ffe2e43 (stage 256's re-read): `core257.read(first, {}, targets, splits)`; `at_grid_end` now returns None under 20 readable fits (A1).
- 18 Dec 06:45 stage 246: early read at step 20k scored (export 04:35–06:31, scoring 06:34–06:40, both on dgx1-b; the PC re-read the same rules). Gates pass. Rule A more (D_A +.079 [.071, .090]); R described +.030; M whole level (−.003), M own less (−.023 [−.039, −.008]); J adds both (+.027, +.020). Memorisation drop .17 vs CV .43; cohort readability alike (B .55, CV .53). Pending: the end-of-training export vs the early copies, and step 50k (described, its own OK).
- 18 Dec 07:20 stage 246: the user OK'd checking the early exports and scoring step 50k when training ends ("Yes, when it ends"). `final246.sh` (PC, `pre/final.pid`) waits for wait_s246.sh train, then runs `burden-s246-compare` (1e-4 rule; CPU early vs V100 final, so float differences are possible and will be reported) and `burden-s246-score-final`. Training ends about 23:30 (s1 is slowest).
- 18 Dec 07:14 stage 257 submitted (desktop session 28783079; the user: "Submit them"): `burden-s257-a` (CPU, 32 cores: V1–V5) and `burden-s257-net` (one GPU: the networks' components, saved on the cluster) both running by 07:17; every submit check passed; code copied to the cluster's `stage257/` with checksums (core257 e73cb208a9ed, score257 748f213df99b, nets257 6e0bfe27f85f, job b020df4622ec). `burden-s257-b` (V6) is submitted when the network job's log says DONE; the user's OK covers it. Waits: `causal/stage257/run/wait_{a,net}.pid`. The cluster's scikit-learn is 1.9.0 (PC 1.7.2); gate G1 checks the old reads there.
- 18 Dec 08:05 stage 256 re-read built, tested and submitted (session 1ffe2e43; the user: "Build and submit"; `causal/stage256/NOTES.md`, last four sections). `reread256.py` (5339b343d638) reads the first job's kept SimCLR box features and heads again, with the old reader O and stage 257's W (its own cluster copies of `core257.py` e73cb208a9ed, `score257.py`, `core254.py`), and runs R256 unchanged under both; words stands / changes clearly / changes at the margin / grid-limited. Made precise at 07:40, before the code ran on ADNI: "changes clearly" counts only seeds whose own pass changed with a clear shift (stricter than `score257.both_needed` per seed); grid-limited as `core257.at_grid_end` with A1; each kept head must be its own fold's (input means within .001 SD). Stand-in tests pass (`test_w_basics.log`, `test_w_end.log`): three made-up worlds give stands, changes clearly and grid-limited; end to end O reproduces the first job within 3.4e-4 and ten spoilt inputs each stop the run. `burden-s256-w` (16 CPU cores, no GPU) running on dgx1-b from 08:05; wait `causal/stage256/run_w/wait.pid`. Nothing read yet.
- 18 Dec 08:08 stage 250: read. `burden-s250-a` and `-b` ran 17 Dec 22:45 to 18 Dec 07:28 on A100s; Run:ai moved job b once (03:23, bin packing), and the three restarted seeds repeat their first attempts' surviving 70 log lines exactly. **Rule R: C4 stands (draft A): 4 of 10 complete on 20,000 subjects (linear 3 of 10), against 6 of 10 (5 of 10) on 2,000; the reference re-reads 6 and 5.** The codes no longer find training subjects' other views more often than test subjects' (−.003 against +.073). Limit, written into the notes after the result: equal steps only; on 20,000 subjects burden is learned later and the codes were still improving at step 20,000, so longer training there is the open control (not started; needs rules and the user's OK). The rules' sign for too little training (every factor lower) is withdrawn in the notes. Finding 3 names the control; rows 230–231 moved to `HANDOFF_verdicts.md` to keep `HANDOFF.md` under 80 KB. `paper/CLAIMS.md` unchanged.
- 18 Dec 08:10 stage 257: `burden-s257-net` DONE 08:07 (52 min on one A100; gate G4: the five networks are stage 252's, 4.7e-06; 16 component files, 1.4 GB, kept on the cluster; `components257.json` and the log came back, no subject ID in either). `burden-s257-b` (V6) submitted 08:11 under the user's "Submit them", running on dgx1-c. `burden-s257-a` still running on dgx1-b (the codes part's log line at 08:13; its report is read when the job ends).
- 18 Dec 09:38 stage 259 claimed, rules written, built and tested, not submitted (session 097eb1a4, which ran stage 250; the user: "Write the rules"; `causal/stage259/NOTES.md`). Question: do stage 250's ten 8-unit codes (20,000 subjects, 4 of 10 complete at 20,000 steps, still improving) make the matched width reliable when trained on to 200,000 steps, so that each subject is seen as often as in stage 76 B? Rule R259 on the codes complete at 200,000 steps: 9–10 rewords C4, 8 unresolved, 7 or fewer C4 stands with both controls. Nine blocks of 20,000 steps per seed, so a Run:ai move costs one block at most. Read from stage 86's logs before any code: a plain `--init-run` start doubles the prediction loss for 4,000–5,000 steps (its two linear maps start at random), so each block carries its state over through a stage-local trainer copy (`causal/stage259/warm.py` = the cluster's tracked trainer plus `--carry-state`, 39 added lines; without the option it gives the tracked trainer's model exactly). Stand-in on the PC: carried start prediction loss .154 after .154, plain .545; a chain killed mid-block and started again ends in the same models as an unbroken one; 17 unit tests; dry run of `submit.sh` clean; `score.sh` reproduces stage 250's stored scores exactly. Two A100 jobs of five seeds, about 37–42 hours each: **needs the user's OK**; nothing is on the cluster.
- 18 Dec 09:41 stage 257, job a read (`causal/stage257/NOTES.md`, "Read: job a"): **V1 to V4, all eight verdicts stand** under reader W on the 1,014 (G1: stage 235's 24 reads exactly; G2 3.0e-08; no set at the grid's end). T1 components .107 → .157 (MTL), .144 → .177 (DGM); codes .117–.122 → .139–.149 and .096–.118 → .113–.131. V1 MTL "no different" stands narrowly: codes − T1 is −.018, −.016, −.008 under W (O +.010, +.015, +.009; the shift is clear in two seeds). V1 DGM "less" −.046 to −.064; V2 "above" both; V3 both; V4 MTL "closed" +.010, DGM "the whole brain still adds" +.055. **V5 (stage 247's 1 mm detail) not read: gate G2 stopped the fine part** (W held to O's settings differs from O by 6.7e-04 on box 214's FLAIR 128-component set; rule 1e-6; T1's sets 2.5e-07). Cause unknown; three made-up attempts on the PC do not reproduce it; a small diagnostic job on the cluster needs the user's OK. `burden-s257-b` (V6) still running.
- 18 Dec 09:50 stage 259 submitted 09:44 on the user's "Submit it" (session 097eb1a4): `burden-s259-a` (seeds 6–10) and `burden-s259-b` (seeds 11–15) started at once, both on dgxa100-c; every submit check passed (`causal/stage259/logs/submit.log`). First block on the real bank, a check of the tools: all ten logs carry the prediction maps and whitening; first evaluations repeat stage 250's last to every printed digit; prediction loss .26–.30 over steps 1–50 (fresh optimiser) and .17–.20 from step 51, where stage 250 ended at .18–.22 (a plain restart: about .5–.7 for thousands of steps). `wait.sh` on the PC (`causal/stage259/wait.pid`, `logs/wait.log`) copies the 90 blocks back and starts `score.sh`; about 20 Dec 03:00 at stage 250's speed if no job is moved. Not yet seen on the cluster: a start that also carries the optimiser (the second block, about 14:15).
- 18 Dec 10:05 stage 257, job b read and the gate failure explained (`causal/stage257/NOTES.md`, "Read: job b", "Why G2 failed"): **V6 not read either**: G2 stopped the nets part (3.7e-04 on box 214's T1 box and whole brain side by side). The stage stands at 8 verdicts read, all stand; 10 not read (V5, V6); no read of those was saved or seen. Cause reproduced on made-up data (`pilot/g2_ties.py`): a measure a 128-wide set does not read takes an identity-kernel setting; eight such settings tie exactly; O takes alpha .001, stage 254's `read_chain` alpha 1; one held person with a near neighbour then differs by ~exp(−gamma d)/2 (1.5e-03 at squared distance 23, 2.4e-07 at 52; R² moves ≤ 5.5e-06; 64-wide sets 1.9e-11, as stage 254's 5.3e-13). Not yet checked on ADNI. Proposed amendment A4, not made: `held_to_old` takes ties in O's order, G2 stays 1e-6, box 214 read first, five tests again, two CPU jobs. Needs the user's OK. Row 254's note now lists 247, 252, 256 only. For session 1ffe2e43 (stage 256's re-read with W): `core257.read` is unchanged and unaffected; only the gate helper `held_to_old` would change.
- 18 Dec 09:51 HANDOFF.md had reached 79,953 bytes with stage 257's row: row 233 (the oldest row no other part of HANDOFF.md cites) moved verbatim to the top of `HANDOFF_verdicts.md`'s table (session 28783079). HANDOFF.md is 78,616 bytes.
- 18 Dec 10:06 stage 256 re-read read (session 1ffe2e43; `causal/stage256/NOTES.md`, "Re-read: the result"): **both R256 verdicts stand under reader W**: MTL kept, 3 of 3 seeds; DGM not kept, 0 of 3; O gives the same words in the same job. Gates pass (O within 3.5e-05 of the first job's reads and gains; W held to O's settings within 1.2e-07 on box 214); no set at the grid's end; `read256w.py` agrees. Reads O → W on the 1,019: T1 components MTL .100 → .152, DGM .140 → .169; stage 218's codes MTL .114–.117 → .140–.141; the two-view code MTL .179–.183 → .220–.225, DGM .159–.164 → .184–.189; SimCLR's 4 mm box averages (the code's input) MTL .176 → .269, DGM .215 → .242, VENT .229 → .423. MTL gains under W: +.079 to +.085 over stage 218's codes, +.068 to +.073 over the T1 components. Described: under W the code reads MTL .044–.049 below its input features (O: +.005), DGM .053–.058 and VENT .026–.033 below, intervals below zero; the loss is in entorhinal and parahippocampal cortex, and 32 units against 64 components is not separated from the two-view training. SimCLR's box averages − T1 components under W: MTL +.117 [+.099, +.137] (described; stage 252's ruled sets wait for stage 257's V6). The job ran 08:05–09:54 (6,524 s on 16 cores). By the rule the code is proposed as the study's ADNI box code and training SimCLR itself can be proposed; the user decides. Nothing committed, resubmitted or deleted.
- 18 Dec 11:43 stage 251 read (desktop session 6abc8f08; `causal/stage251/NOTES.md`, "Read"; `rules.txt` written by `wait_s251.sh` at 00:23): **THE NETWORK**. Gates R, T, L pass. Held out, Δ_net carries on both tables (whole +.046, own +.069, seeds separated); Δ_loss and Δ_pipe none. Δ_net also holds C's prediction term. Found on reading: C's head (`TailCode.head`) is 448 → 100 → 512, so c512's code has at most 100 dimensions. No new stage claimed.
- 18 Dec 11:57 stage 260 claimed (11:47) and its rules written (desktop session 6abc8f08; the user: "Write the rules", then "also run the seed comparison"; `causal/stage260/NOTES.md`): Part L, where c512's network drops the anatomy (layers at 100 components); Part W, stage 251's words under a wider kernel grid; Part S, E512's seed agreement and memorisation against c512. No training. Two jobs to build: `burden-s260-s` (CPU, Part S; the user's request covers its submission) and `burden-s260-l` (V100, Parts L and W; needs the user's OK).
- 18 Dec 11:58 HANDOFF.md had reached 80,024 bytes with stage 260's row: row 236 (the oldest row no other part of HANDOFF.md cites) moved verbatim to the top of `HANDOFF_verdicts.md`'s table (desktop session 6abc8f08).
- 18 Dec 11:58 stage 257, amendment A4 made and the two unread parts submitted again (session 28783079; the user: "Fix and rerun", then "Submit early"; `causal/stage257/NOTES.md`, "Amendment A4", "A4 built"): the G2 check now takes settings that score the same in the old reader's order (smallest alpha first) and runs on box 214 before any box is read; tolerance 1e-6 unchanged; reader W (`core257.read`) and V1–V4 untouched. Tests on the new code: basics (with a new near-twin test: 1.5e-03 before, 3.3e-15 after), codes, fine, nets pass; the worlds part's gate tests pass, its four made-up worlds were still running at submission (the user chose not to wait). `burden-s257-c` (V5) and `burden-s257-d` (V6) running since 11:58, code in `stage257/a4/` on the cluster, results to `adni/stage257/a4/`; the first run's code and stopped reports are untouched. The tie explanation is not yet confirmed on ADNI: G2 passing there is its test. Nothing committed.
- 18 Dec 12:05 stage 257 under A4, gate G2 on ADNI (session 28783079; `causal/stage257/NOTES.md`, "G2 under A4 on ADNI"): V5's job passes G2 (at most 2.4e-13; this morning 6.7e-04) and reads on, due about 13:30. V6's job fails G2 again with the same 3.7e-04 on the T1 box and whole brain side by side, and stopped with no reads: tie order among alphas is not the cause for that set; cause unknown; nothing more changed without the user.
- 18 Dec 12:07 stage 260 part S built (`seeds260.py`, 8 tests pass, dry run passes) and submitted 12:05 as `burden-s260-s` (CPU; the user: "also run the seed comparison"); `wait_s260_s.sh` (PID 2668941) writes `causal/stage260/rules_s.txt`. Parts L and W are being built; their V100 job needs the user's OK.
- 18 Dec 12:18 stage 261 claimed (12:16) and its rules written (desktop session 42dec8a5, a fork of 28783079; the user asked whether the box's PCA components are the right comparison under Yao et al.'s theory, then "Write the rules"; `causal/stage261/NOTES.md`). Question: measured the way the theory defines content (what T1 and FLAIR share: all of it, nothing else), do stage 218's per-box codes capture it better than CCA at 32 units, and are they complete and clean? Fitted on the bank's 1,121 training people, read on its 431 held-out people; no FreeSurfer in any rule. R1: code − CCA on the share of the other scan's box predicted; R2: does the rest of the box add to the code; R3: code − CCA on the share of the code the other scan predicts. Margins from a noise check with stage 249's flows (at least .02; above .05 the stage stops and goes back to the user). Not built, nothing submitted. Row 232, the oldest uncited row, moved verbatim to `HANDOFF_verdicts.md` at 12:18 (HANDOFF.md 77,227 bytes).
- 18 Dec 12:20 stage 257, diagnostic of G2 on V6's box 214 submitted (session 28783079; the user: "Run the diagnostic"; `causal/stage257/NOTES.md`, "Diagnostic of G2"): `diag257.py` runs score257.py's nets part up to its gate and, in its place, reports per feature set which settings O and the check take where they differ, their score gaps in each code path's arithmetic, whether each path at the other's setting gives the other's prediction, and how near the people who differ are to a fitting row. Only differences, settings, counts and ranks; no read of any set; V6 stays unread. Tests pass on made-up data and the stand-in world. The worlds test part passed at 12:10, so all five pass on the A4 code.
- 18 Dec 12:22 stage 260 part S read (desktop session 6abc8f08; `causal/stage260/rules_s.txt`, NOTES "Read: part S"): gates pass; rule A agrees more (a E512 .917 against c512 .605, D +.312 [+.309, +.320]); rule M: both memorised (E512 drops .44–.49, c512 .42–.45; ae512 and P512 not); reading: the fix goes ahead. HANDOFF row 260 updated. Parts L and W still being built (`layers260.py`, `score260.py` written; stand-in layer check running), submission needs the user's OK.
- 18 Dec 12:23 stage 256 width control submitted (session 1ffe2e43; the user: "Build and submit"; `causal/stage256/NOTES.md`, "Width control"): `burden-s256-c`, one CPU job on dgx1-b, started 12:23. Rule R256b (written 11:00 before any code; amendment A1 "no shortfall" 11:11 before any run): under reader W, is the code's shortfall against SimCLR's features (MTL −.045) the two-view training's (the code reads ≥ .03 below 32 plain components in two of three seeds) or the width's (32 components read ≥ .03 below 64)? Reads the 64, the 32, the three codes and three untrained heads with O and W; nothing trained. It uses the reader files the re-read ran with (pinned copies in `causal/stage256/`; stage 257's own files changed at 11:00). Stand-in tests pass (four made-up worlds give the four words; twelve spoilt inputs each stop it). Not read yet.
- 18 Dec 12:26 stage 257, the G2 diagnostic read (session 28783079; `causal/stage257/NOTES.md`, "Diagnostic: the result"): on box 214 two sets differ, each in one fold, one measure (DGM), one person: T1 box + whole brain 3.7e-04 and simclr 4mm 7.5e-07. In both the check and O take different alphas whose training scores tie exactly in O's arithmetic and are one rounding step apart (2^-61, 2^-62) in read_chain's; at the same setting the two give the same prediction within 1.8e-17. The person who differs is the fold's nearest to a fitting row. Reads move by at most 1.4e-06 (DGM group 1.8e-07). Not a fault in either reader. Amendment A5 proposed (G2 also passes cells that are ties up to rounding and agree at each setting); needs the user's OK, then one CPU job for V6. V6 still unread.
- 18 Dec 12:34 stage 262 claimed (12:32) and its rules written (desktop session 6abc8f08; the user: "can we run twonn on the whole amigo test set?", then "Write the rules"; `causal/stage262/NOTES.md`): E512's held-out TwoNN on 250 → 1,961 new people (ADNI 396 held out + stage 246's 1,565 AMIGO rows), with a positive control of known widths first (gate C), each cohort apart (rule K), gates G (stage 244's c512 values) and X (export). Not built; one CPU job, needs the user's OK. Next free number 263.
- 18 Dec 12:43 stage 257, amendment A5 made (session 28783079; the user: "Make A5 and rerun"; `causal/stage257/NOTES.md`, "Amendment A5"): G2 also passes a set whose cells past 1e-6 are ties up to rounding (the two settings within 1e-12 in both arithmetics, each path gives the other's predictions at both within 1e-9, scores agree over the grid within 1e-12); those cells are listed in the report. Code: `core257.rounding_ties` (with `old_tables`, `chain_tables`), `score257.Job.gate`; `core257.read` unchanged. New tests pass (basics: the first check's 26 near-twin cells are ties, a planted arithmetic change is not; worlds: the gate passes 49 such cells and lists them). All five parts running; then `burden-s257-e` (V6 only). The 11:58 code is in `as_submitted_1158/`.
- 18 Dec 12:47 stage 259, looks while it runs (session 097eb1a4; the user: "is it possible to export the intermediate results and see if they are improving?"): added `causal/stage259/progress.sh` (the trainer's own evaluations per seed: table, CSV, figure in `progress/`) and `interim.sh` (the rule's scoring of each block end that all ten seeds have finished, into `interim/`). Both describe; rule R259 is still read once, at 200,000 steps. Run:ai moved job b once (10:09:24, bin packing, dgxa100-c to dgxa100-b, both A100): seeds 11–15 restarted their first block. Look 1 at 12:46 (30,000–38,000 steps, the trainer's linear burden value, not the rule's reading): of the six codes not complete at 20,000 steps, seed 15 rose .56 to .84 and seed 13 .72 to .79 (its left–right value fell .64 to .53); seeds 6, 9, 11 are up .03 and seed 12 down .03, against .009 on average between two evaluations; the four complete codes rose .03–.07. No block finished yet; first interim scoring about 15:15.
- 18 Dec 12:50 stage 257, V5 read (session 28783079; `causal/stage257/NOTES.md`, "Read: V5 under A4"): **all four V5 verdicts stand ("no different")**. Under reader W the 1 mm-only part beside the 2 mm part gains −.003 to −.002 (intervals within ±.007), and O's cost of width (T1 DGM −.022 for 128 against 64 components) is gone, so nothing was hidden behind it. Gates pass (G1 1.6e-14, G2 2.4e-13 before any read); no set at the grid's end. No 1 mm box model is proposed; 2 mm stays. Stage 247's verdict loses stage 254's note (row 254 updated; 256 marked as standing by its own re-read). Stage 257: 12 of 18 read, all stand; V6 waits for its A5 rerun.
- 18 Dec 13:00 stage 263 claimed (12:54) and rules written (desktop session 5783f9ed, started by 6abc8f08; the user's question relayed by 6abc8f08: "also can we test the causal discovery on these outputs?", meaning E512's codes). Found on reading: stages 115/115b already ran the user's design for a whole-brain code (the code's graph against its untrained twin's; the image as one block node), with no disease link beyond the twin by the kernel test. The user chose, in this session: "Block, stage 237's graph", "E512's untrained twin", "Linear block test". Rules in `causal/stage263/NOTES.md`: E512's T1 code cut to 20 components as one node in stage 237's graph b on the 303 and stage 232's subsamples; rule R263 = stage 115b's B2 over pTau217, Aβ42/40, NfL, GFAP, tau PET and cognition; gates G1–G2 (stage 237's data and draws), G3 (exports), G4 (the test path equals causal-learn's PC on ADNI). Noise check (simulation at n 303) next; next free number 264.
- 18 Dec 13:09 stage 259, the second block's start seen on the cluster (a check of the tools, session 097eb1a4): seed 9 finished its first block at 13:04 (3 h 20 min); the second block's log says it carried the prediction maps, whitening, momentum copy and the optimiser at step 20,000; its first evaluation repeats the first block's last to every printed digit; prediction loss .183 over steps 1–50 after .179, so no bump. No traceback; job a not moved, job b moved once (10:09).
- 18 Dec 13:18 stage 256 width control read (session 1ffe2e43; `causal/stage256/NOTES.md`, "Width control: the result"; `burden-s256-c` ran 12:23–13:12 on dgx1-b): **R256b under W: MTL not separated, DGM the width's.** Gates pass (W held to O within 1.2e-07 on box 214, eight representations; the re-read's reads again exactly; the first job's untrained heads within 3.7e-05); no fit at the grid's end; `read256c.py` agrees. Reads under W, MTL / DGM / VENT: 64 components of SimCLR's features .269 / .242 / .423; 32 components .239 / .188 / .387; the code .220–.225 / .184–.189 / .390–.397; untrained heads .176–.202 / .109–.138 / .305–.342. MTL: the code minus the 32 −.015, −.014, −.019 (intervals below zero, short of .03); the 32 minus the 64 −.0297 [−.038, −.023], .0003 short of the margin, so the word hangs on that. DGM: the code minus the 32 +.001, −.001, −.004; the 32 minus the 64 −.054 [−.069, −.040]. By the rule nothing new is proposed; R256 and its two proposals are unchanged and the user's to decide. Post-hoc: at equal width two-view training loses nothing on DGM or VENT and little on MTL, but it is also no better than 32 plain components of the frozen features on these T1 reads. HANDOFF row 256 was shortened to fit (two old-reader asides are in the stage notes only).
- 18 Dec 13:22 **stage 256's code adopted as the study's ADNI box code** (the user at 13:20: "Adopt it", to this session's question after the width control; session 1ffe2e43; `causal/stage256/NOTES.md`, "Decision"). It is the two-view (T1–FLAIR) InfoNCE head, 32 units per box, on frozen OpenMind SimCLR features (4 mm channels averaged per GEO256 box), seeds 42, 1, 2. Describe it as standing on SimCLR's features: under reader W it reads MTL .22 against .14 for stage 218's code, but no better than 32 plain components of those features, and 64 components read more. No export in stage 218's form exists yet: the cluster holds the box features and the cross-fitted heads (`adni/stage256/`); a same-split export for all 1,552 people is one small job and needs the user's OK. Training SimCLR itself with the two-view loss is still undecided. Stage 218's codes and the stages read on them are unchanged. HANDOFF.md is 79878 bytes, close to its 80,000 limit.
- 18 Dec 13:27 stage 263 built (desktop session 5783f9ed): `score263.py`, `noise263.py`, `test_score263.py`, the job,
  submit and wait scripts. Unit tests pass (the copied `linear_p` equals both copies of stage 115's `block_graph`; the
  factory PC equals causal-learn's own; the sink rule equals stage 237's `sink_pc`). Build notes in the stage's notes
  (G3 also checks 512 units, each export's recorded step and a float32-aware rank). The cluster checks of
  `submit_s263.sh` pass dry. Noise check running on the PC (worlds E, A, N; about 1.5 h at 4 workers on the busy PC);
  end-to-end stand-in test running. The user asked whether the image node is the whole 512-unit code or a chart:
  neither, its top 20 components (stage 260 part S's cut); 10 or 15 offered before any ADNI result.
- 18 Dec 13:30 stage 263: the user kept the image node at 20 components ("Keep 20", to this session's question
  after explaining the cut; `causal/stage263/NOTES.md`).
- 18 Dec 13:34 stage 264 claimed (13:31) and rules written (desktop session b73a1a23, a fork of d5a01eb4; the user: "Write the rules", to "Write the rules for an untrained-code reference stage?"): does stage 221's per-box seed agreement (median R² .75, the middle column of this session's figure
  `figures/box_identifiability/`) exceed that of the same networks before training (stage 213's untrained twins, `adni/stage213/exports/`)? Rule R264 at matched width with reader W, margin .05; no training; one CPU job, not built, needs the user's OK
  (`causal/stage264/NOTES.md`). HANDOFF.md was 79,878 bytes, so section 8's two oldest rows that sections 1 and 4 do not cite (234, 235) moved verbatim to the top of `HANDOFF_verdicts.md`'s table; section 8's opening line now says 237.
- 18 Dec 13:46 stage 257, V6 resubmitted under A5 (session 28783079): all five test parts pass on the A5 code (core257 5b70bbf8b24d, score257 811d98bc40bb); `burden-s257-e` (CPU, V6 only, code in `stage257/a5/`, results to `adni/stage257/a5/`) submitted 13:46. Due about 15:15.
- 18 Dec 13:50 stage 257, V6 under A5: G2 passes on ADNI (one cell past 1e-6, the known tie up to rounding); `burden-s257-e` reads on, due about 15:15.
- 18 Dec 14:06 stage 264 built and tested (session b73a1a23; the user: "Build it"; `causal/stage264/NOTES.md`, "Build"). Both test parts pass on `score264.py` f8d30c370f84: three made-up banks read "raises" (+.25),
  "less than .05" (+.000) and "lowers" (−.26), and every gate stops when made to fail. The tests found two flaws in the rules, fixed before any run on ADNI: A2 (13:49), the matched read cuts only the target, since
  cutting the predictor too made a fully reproducible code look irreproducible (a made-up box read −.10 before, +.80 after); A3 (13:52), a wide interval blocks only the small-change reading (a +.65 to +.76 lead had read
  "unresolved"); A1 (13:49) adds "unresolved". Reader W is checked by a digest of `core257.read` and its settings: the PC's and the cluster's `core257.py` differ only in stage 257's own gate fix. The dry run of
  `submit_s264.sh` passes every check. Not submitted: needs the user's OK.
- 18 Dec 14:14 stage 256 export submitted (session 1ffe2e43; the user at 13:25: "Build and submit"; rule R256x in `causal/stage256/NOTES.md`, written 13:37 before any code): `burden-s256-x`, one CPU job, started 14:14. It trains one head per seed (42, 1, 2) on the bank's 1,121 training people from the kept SimCLR box features, as the first job trained its same-split heads, and writes everyone's codes in stage 218's form to the cluster's `adni/stage256/exports/` (`s{seed}.npz`, `head_s{seed}.pt`). The files keep a `pending_` prefix unless the export reads level with the adopted cross-fitted code under W in every seed and group (margin .03). Stand-in tests pass (`test_x_basics.log`, `test_x_end.log`). Not read yet.
- 18 Dec 15:03 stage 257, V6 read and the stage's reading (session 28783079; `causal/stage257/NOTES.md`, "Read: V6 under A4 and A5" and "Stage 257's reading"): `burden-s257-e` ran 13:46–14:59, all gates pass (G2 under A5: one tie up to rounding). **V6: five stand; MAE on DGM changes clearly, "not better" → "better"** (MAE − T1 components +.076 [+.056, +.097] under W, +.041 under O; shift +.035 [+.015, +.055]). SimCLR's DGM pass is firm (+.110; over T1 box + whole brain +.051). **Stage 257: 17 of 18 verdicts stand, one changes; none grid-limited**, so by its rules W is proposed as the standard readout for box reads (the user decides). Marked in stage 252's NOTES.md and row; row 254's note now says every listed verdict has been re-read.
- 18 Dec 15:21 stage 256 export read (session 1ffe2e43; `causal/stage256/NOTES.md`, "Export: the result"): `burden-s256-x` ran 14:14–15:11 on one pod, all gates pass. **R256x: accepted.** Under W the export (one head per seed, fitted once on the bank's 1,121 training people) reads level with the adopted cross-fitted code in every seed and group: VENT +.006 to +.009, MTL +.002 to +.009, DGM −.002 to +.007, every interval spans zero; W never at its grid's end. The heads stop best at steps 2,600–2,700 and match at .60, as the first job's same-split heads did. Described under the old reader O: one of nine intervals is barely clear of zero (DGM, seed 1: −.018 [−.037, −.0005]; +.007 under W). **The adopted code is now on the cluster as `adni/stage256/exports/s{42,1,2}.npz`** (stage 218's form: `{split}_t1`, `{split}_flair` float32 (people, 256 boxes, 32 units), `{split}_ids`; all 1,552 people; 102 MB each; load with `score218.load_view`), with `head_s{seed}.pt` (`w`, `mean`, `sd`) for coding new people from their SimCLR box features. Limits: only the 156 test people's codes come from a head that never used them (the cross-fitted heads in `adni/stage256/` cover the 1,019 scored people); the FLAIR side is not read against FreeSurfer; level at .03 would let .02 pass (largest gain .009, highest upper bound +.023). Nothing committed, resubmitted or deleted.
- 18 Dec 14:24 stage 263's noise check read (simulated, n 303; `causal/stage263/NOTES.md`, "Noise check: the
  result"): world E (null) "adds none" in 100 of 100, no false "adds"; world A (the twin at a third of the R²) "adds"
  7.5%, "unresolved" 82.5%, "adds none" 10%; world N "adds none" in 40 of 40. The change rule does not apply. The image
  reaches the graph almost only through cognition, so Δ rarely reaches 1.0 in all three seeds.
- 18 Dec 15:26 stage 263's "adds" line lowered from 1.0 to .5, before any ADNI result (the user: "Lower to .5", to
  this session's question; at .5 world A reads "adds" in 75%, E and N in 0%). Rules, scorer, test and submit check
  changed with it; the stand-in test reruns.
- 18 Dec 15:25 stage 264 submitted (session b73a1a23; the user: "Submit it"): Run:ai `burden-s264`, CPU, 16 cores; `score264.py` f8d30c370f84 and `job_s264.sh` 5d221162e79e in `stage264/`. Every submit check passed
  again; G1, G2 and G5 pass at load (1,121 fitting people, 431 read people, 256 boxes, six codes). `causal/stage264/wait_s264.sh` copies back the report, the rules text and the log.
- 18 Dec 15:52 stage 263: the stand-in test passes on the final code (the .5 line) and the dry run of
  `submit_s263.sh` passes; waiting for the user's OK to submit `burden-s263`.
- 18 Dec 15:54 stage 263 submitted with the user's OK ("Submit it"): `burden-s263`, one CPU job (16 cores, not on
  h1–h3); `wait_s263.sh` watches it from the PC.
- 18 Dec 15:55 stage 264 read (session b73a1a23; `causal/stage264/NOTES.md`, "Readings"): **training raises seed agreement (grid-limited)**. `burden-s264` ran 15:25–15:48 and every gate passed (G3: all 768 box-seeds
  rebuild stage 221's shared parts; G4: its seed agreement to 2.2e-16 in 236 boxes). At matched width the trained codes agree .954, their untrained twins .616: d +.328, +.339, +.342, intervals about ±.01, every
  box read rises by .05 or more. The flag: the twins' reads took W's largest gamma in 45% of fits; stage 221's reader, whose gammas scale with the part's width, reads them the same (.615; post hoc). The figure's own
  measure: .755 against .580. Expectation wrong on the twins' first direction (.685, not above .8). HANDOFF.md passed 80 KB, so row 237 (the oldest uncited) moved to `HANDOFF_verdicts.md`.
- 18 Dec 16:03 stage 264's figure redrawn (session b73a1a23; the user: "Redraw it"): `figures/box_identifiability/` puts the untrained networks beside the trained codes in all three columns
  (first direction r .91 / .69, seed agreement at matched width .95 / .62, other-box share .08 / .39) and maps what training adds per box. A slip in the stage's readings is corrected in place.
- 18 Dec 15:49 stage 260 part X read (desktop session 6abc8f08; `causal/stage260/rules_x.txt`, NOTES "Read: part X"): gates pass, both old tests
  reproduce exactly. W_E: wider agrees less (a20 E512 .663 against E20 .744, −.081 [−.090, −.076]; I expected more, wrongly). W_C: wider agrees
  less (c512 .392 against C20 .720, −.328 [−.336, −.324]). I +.247 [+.238, +.256]. Post hoc: a wide contrastive code's 20th direction is barely
  reproduced (E512 .005, c512 −.004), so part S's .917 reflects the whole 512-unit code reaching the other seed's top 20.
- 18 Dec 16:05 stage 260 parts L and W built (desktop session 6abc8f08): job, score job, watcher, `submit_s260.sh l`; the layer check also passes
  with the cluster's root warm.py; dry run passes. Stage 262 built: `export262.py`, `score262.py` (16 tests; the copies match their originals
  exactly; a stand-in of known width reads nearest its own worlds), the export check on stage 251's stand-in, dry run passes. Neither is
  submitted: `burden-s260-l` (with `-l-score`) and `burden-s262` need the user's OK.
- 18 Dec 16:04 stage 263 read (`burden-s263` ran 15:54–16:02 on dgx1-a; `causal/stage263/NOTES.md`, "Result"): gates
  G1–G4 pass; **R263 "unresolved"** (Δ +.56 / +.50 / +.12; seed 1 exactly on the .5 line). Cognition is the only
  disease node either block links to: E512's in 1.00 / .94 / 1.00 of subsamples, its untrained twin's in .47 / .47 /
  .94. No biomarker links to either; E512's block reads more of each (adjusted partial R² .04–.10 against −.02–.07),
  but cognition separates them, and with cognition as a sink they still rarely link. FLAIR: the twin's link moves with
  seed and view, E512's does not. Memorisation and acquisition do not carry it.
- 18 Dec 16:44 stage 259, interim scoring 1 (described; rule R259 is read only at 200,000 steps; session 097eb1a4): at 40,000 steps 6 of 10 codes are complete (s6, s7, s8, s10, s14, s15; at 20,000 steps 4: s7, s8, s10, s14) and 5 hold linearly (s7, s8, s10, s14, s15; before 3). Gained s6 (last own-part direction −.05/−.04 to .65/.67) and s15 (.08/.13 to .73/.75); none lost; s9, s11, s12, s13 unmoved (last direction ≤ .25). G1, G2 (block 1) and G4 pass. The trainer's burden value did not foretell it (s6 complete at .67; s13 past .75 and not complete). The pass took 72 minutes for 30 codes on the loaded PC, so `interim.sh` now scores one block end per call and `interim_join.py` joins them (a code reads the same to the last digit whatever else is in its call). `LOOP=1 interim.sh` runs in the background of this session.
- 18 Dec 16:42 stage 260 parts L and W (`burden-s260-l`, V100) and stage 262 (`burden-s262`, CPU) submitted (desktop session 6abc8f08; the
  user: "Submit both"). Both run on dgx1-a and passed their import checks. Part L's first network passes gate E. The watchers (`wait_s260_l.sh`,
  which also submits `burden-s260-l-score`, and `wait_s262.sh`) copy the aggregates back and read the rules.
- 18 Dec 17:01 stage 262 read (desktop session 6abc8f08; `causal/stage262/rules.txt`, NOTES "Read"): gates G, X and T pass; rule K: the cohorts do
  not add (+1.71); gate C fails in both families (worlds of every width rise +1.3 to +2.6 from 500 to 1,961 people, so the rise cannot separate 15
  from 30). **R262: unmeasured at this number of people.** Described: E512's TwoNN falls with n (27.7 → 5.5); SABRE 2.93, POPPY 1.54. Post hoc:
  near-duplicate rows (the manifest has one session per subject; the codes are unchecked). HANDOFF.md needed room: row 238 (the oldest uncited)
  moved to `HANDOFF_verdicts.md`.
- 18 Dec 17:09 stage 246, interim read at step 40,000 submitted (desktop session 00ba4a85; the user: "Yes, step 40k"; described only,
  verdicts stay with step 20,000; NOTES "Interim read at step 40,000", written 17:05 before any result): CPU job `burden-s246-interim40k`
  (`job_interim246.sh` 00b70e323fa5) exports each B seed's `model_40000.pt` and runs `score246.py` unchanged with it in the step-50,000
  slot, over links to this morning's frozen copies; writes only `adni/stage246/interim40k/` and `adni/runs/<B>_step40k/`. `interim246.sh`
  on the PC (`causal/stage246/pre/interim.pid`, log `pre/interim.log`) waits, copies back, checks gate I and writes
  `causal/stage246/interim40k/summary.txt`. `final246.sh` (tonight's step 50,000) is untouched.
- 18 Dec 17:12 stage 262 check D (post hoc; the user: "Run the check"; definitions written 17:05, `burden-s262-d` ran 17:08–17:09 on dgx1-a;
  `causal/stage262/dupcheck.txt`): **near-duplicates explain the fall.** 19 pairs, the same in all three seeds (5 byte-identical scans; SABRE 14,
  ADNI 3, POPPY 2; image correlation .84–1.00 against .53 for typical neighbours), are 2% of the pool and carry 84% of TwoNN's sum. Without one row
  of each, the curve rises like the worlds' (28.6 at 250 → 32.5 at 1,942, G +2.1), so R262's "unmeasured" stands. Post hoc: 32.5 sits in the
  D = 20 worlds' range in both families. The extra bank needs one row per pair dropped in later use.
- 18 Dec 17:24 stage 262 check O (post hoc; the user: "Run that check"; definitions written 17:15, `burden-s262-o` ran 17:17 on dgx1-a;
  `causal/stage262/overlap.txt`): **no overlap found.** None of AMIGO's 98 ADNI roster numbers is in the bank, and no AMIGO ADNI row is close to a
  bank person in code. Check D's 3 ADNI pairs lie inside ADNI's own held-out set (different subjects, near-identical scans): the 396 people stage
  244 read its held-out width on. Whether they lowered that reading, and whether the training people hold more such pairs, is unchecked.
  HANDOFF.md needed room again: row 240 (the oldest uncited) moved to `HANDOFF_verdicts.md`.
- 18 Dec 17:36 stage 262 check B (post hoc; the user: "Run that check"; definitions written 17:29, `burden-s262-b` ran 17:32 on dgx1-a;
  `causal/stage262/bank.txt`): gate passes (all 15 of stage 244's held-out t_m reproduced). **Width: the pairs moved stage 244's width.**
  Without one person of each of the 3 held-out near-twin pairs, held-out TwoNN at 128, 512 and 1,024 units is 22.8, 24.2 and 23.2 (was 14.8, 15.4,
  15.0); E512 33.9 (was 18.7). **Leak: 2 train–held-out near-twin pairs**, no train–train pairs; all 5 pairs are in every code and seed, with
  scans correlating .84–.96 (none a byte copy). Finding 9 and A1 ("at most about 15") are flagged in HANDOFF section 4; rewording them is the
  user's call.
- 18 Dec 17:50 stage 262 check R (post hoc; the user: "Redo the calibration"; synthetic, on the PC; definitions written
  17:40, run 17:42–17:46, post-hoc reading defined 17:48): stage 244's no-noise held-out W_0 without the 3 near-twins is
  **24.7 over 128–1,024 units (was 15.4)**; curves at 393 people read ~0.4 lower. The defined few-direction table is not
  usable (at D ≥ 20 it drops the high worlds). Post hoc: W_0 spans 20–31 across the curves' curvature conditions (was
  12.5–18); the few-direction (F) worlds that read like ADNI have D ≈ 18 (15–25), H 19.1, S 25.8 (= W_0, a check).
  Finding 9 flag updated; finding 9 and A1 unchanged (the user's call). Pooled readings not redone.
- 18 Dec 17:53 stage 260 parts L and W read (`burden-s260-l-score` ran 16:55–17:48 on dgx1-a; gates E, R, T, O pass).
  **L: the pooling**: TailCode's pooling drops anatomy C's map holds (Δ_pool whole +.053, own +.057, seeds separated);
  Δ_rank carries (+.046, +.063), so not the cap; the hidden layer adds nothing; at 100 components C's map reads more than
  E's (−.029, part; the cut keeps less of E's map). Fix by the rules: a readout keeping the map's layout, E's encoder one
  (part S: goes ahead). **W: change, one word**: stage 251's whole-table loss none → part (+.010) under the wider grid;
  Δ_net still carries. The wide grid's kernel still sits at its top gamma in every fit (described).
- 18 Dec 19:09 stage 261 built (13:15; the user: "Build it" to "Build stage 261 and run its noise check on the PC?"): `core261.py`, `score261.py`, `noise261.py`, the tests (four parts pass on the final code; every gate bites on a made-up bank) and the cluster scripts (dry run: the cluster's exports, box map, modules and bank are the ones stage 257 read). The full noise check ran on the PC 13:10 to 19:05 (18 worlds, low priority): margins R1 .083, R2 .078, R3 .167, all above .05, so by the rules the stage stops and goes back to the user; nothing read on ADNI, nothing submitted. A more curved form of the same content always read lower P and Q and higher G (two forms at one curvature: P within .01), so curvature alone can give the three expected outcomes; the opposite readings it cannot give (`causal/stage261/NOTES.md`). Row 241, the oldest uncited row, moved verbatim to `HANDOFF_verdicts.md` at 19:09 (HANDOFF.md 79,310 bytes).
- 18 Dec 20:50 stage 257, decision (session 28783079; the user: "Adopt it"): reader W (`core257.read`: stage 254's `read_chain` with gamma to .3) is the standard readout for box reads from now on. Recorded in stage 257's NOTES.md ("Decision"), row 257 and section 3's tools table. Old reads are never set beside W's.
- **18 Dec, 21:17:** stage 265 submitted (session started by 9dc31f2d; the user: "Submit the jobs"): TailCode (T),
  its gauge (Tr: running), the prediction term (P) and both (TP) put back on E512, 12 V100 jobs; amendment A1 before
  any run (the user: "Scale to E's map") scales the tail features to E's untrained map, since at unit size the branch
  collapsed the code on the stand-in. wait_s265.sh scores and reads the rules.
- 18 Dec 22:45 stage 246 done: the end-of-training step-20k exports match the early copies (largest difference 1.5e-5, rule 1e-4; the early read stands). Final rules equal the early read's. Step 50k described: D_A +.078, M whole +.007, M own −.016 [−.029, −.000] (passes per person explain at most about a third of the own-part gap; post-hoc).
- **19 Dec, 00:49:** stage 261's two checks after the stop are read (session 42dec8a5; the user, via session d5a01eb4: "Send them"; plan in its NOTES.md at 18 Dec 21:55, before any result; made-up data, on the PC, 21:51 to 00:43). W's grid is not the cause: under 2% of the curved forms' readable fits take the largest gamma, and adding smaller alphas moves no margin. With 2,686 fitting people (1,121 + AMIGO's 1,565) the margins fall only to R1 .065, R2 .059, R3 .189, so the stop stands. Back to the user: close it, or the one-sided amendment. To keep HANDOFF.md under 80 KB, row 243 moved to HANDOFF_verdicts.md.
- **19 Dec, 01:18:** stage 259 moved from Run:ai to CREATE (session 097eb1a4; the user, about 00:14: "can you run the
  synthetic dataset on the create cluster instead"). Run:ai had stopped the two jobs nine times in 15 hours (bin
  packing four times, another project's workload three times, twice no reason; the project used 20 GPUs with a quota of
  1), so 16 of 90 blocks were done. Copied to the user's CREATE scratch with equal sha256: the code, the 20,000-subject
  bank (43 GB) and stage 250's runs. Tested in a preflight there: a Run:ai model is evaluated the same (median
  difference 3e-9); ten trainers on one A100 80GB take .61 s a step (five: .38). Hand-over at 01:06: both Run:ai jobs
  suspended (not deleted; do not resume), their 16 finished blocks copied, CREATE job 39386072 began the ten chains on
  arc-hpc-vm064, each start repeating the block before (largest difference 1e-5). Follow-up job 39386215 for after its
  48 hours. `wait.sh`, `interim.sh` and `progress.sh` now read `causal/stage259/cluster.env`; the watcher runs again.
  About 50 hours (an estimate): early on 21 Dec. CREATE's node arc-hpc-comp202 has a GPU PyTorch cannot use; left out.
  Recorded in stage 259's NOTES.md (a dated change before any result, and two readings).
- **19 Dec, 08:10:** stage 266 read (a session started by 9dc31f2d, study 4; the user: "Check whether augmentations of
  images are sufficient to prevent memorisation"). Six V100 jobs ran 18 Dec 20:49 to 19 Dec 07:28 on dgx1-a, one pod
  each, no retries; scoring 07:33–07:48; every gate passes. **Augmentation is not sufficient.** Moderate (5 voxels, 8°,
  gamma, brightness field, noise) cuts E512's own-part drop from .47 to .28 at no measurable cost to anatomy or seed
  agreement. Strong (8 voxels, 15°, larger intensity changes, blur) cuts it to .13, still about five times d*, and
  lowers held-out M (own −.020, interval below zero; unresolved against .03). Augmentation shrinks the seeds' own parts
  and narrows the codes; what is left stays about 80% memorised. Moves and intensity were not separated. Recorded in
  stage 266's NOTES.md and HANDOFF section 8.
- **19 Dec, 08:00:** stage 265 read (row 265; `causal/stage265/NOTES.md`, "Results"). Every gate passes. Leave both
  out: TailCode reads none on E512, but its branch holds ≈.00002 of the code at step 20,000 (E left it idle); the
  prediction term costs (M whole −.049, own −.064, a .659 against .917, still memorised); the running gauge is
  preferred by the rules, weakly. Row 245, the oldest uncited, moved to `HANDOFF_verdicts.md` (HANDOFF past 80 KB).
- **19 Dec, 09:01.** Stage 268 (desktop 01a28d74) joined the three E512 seeds per view at 10k and 20k.
  One approved CPU scoring job, no retraining. The combined code improved held-out FreeSurfer R² by
  .013–.014 in all four comparisons. See `causal/stage268/NOTES.md` and `rules.txt`.
- **19 Dec, 09:11.** Stage 270 compared four readouts per frozen E512 seed at 10k and 20k.
  Joint linear and RBF scored highest, +.0046 to +.0057 over the original two-stage reader.
  No .010 gain. Against wider tuning every interval spans zero. See `causal/stage270/NOTES.md`.
- **19 Dec, 09:12.** Stage 269 read the final E512 layer with direct Gaussian kernel ridge.
  One approved CPU job used six exports. Direction retained 94–96% of raw R², while magnitude
  alone showed no clear positive prediction. Raw led in all four paired comparisons, three
  above the .010 margin. See `causal/stage269/NOTES.md` and `rules.txt`.
- **19 Dec, 09:24.** Stage 267 (desktop 2861382a) built, not submitted: what drives E512's memorisation? Four levers,
  each one change from E512: V VICReg in place of the InfoNCE, K early stopping (checkpoints every 1,000 steps, picked
  by validation loss), W one encoder for both views, R the scan alone. Rules in `causal/stage267/NOTES.md` (stage
  266's words, per lever); copy check, 31 tests and a dry run pass. Twelve V100 jobs and a CPU scoring job wait for
  the user's OK. Rows 246–247, the oldest uncited, moved to `HANDOFF_verdicts.md` (HANDOFF would pass 80 KB with row
  267).
- **19 Dec, 09:38.** Stage 267 submitted (desktop 2861382a) after the user's "Submit it". The first try (09:33)
  stopped at the Run:ai check, nothing copied: the head node's login had expired; the user logged in again ("Logged
  in"). `submit_s267.sh` re-ran every check, copied the five files into the cluster's `stage267/` (checksums checked)
  and submitted twelve V100 jobs `burden-s267-{v,k,w,r}-s{42,1,2}`; `wait_s267.sh` (PID 3265704) watches them and
  submits `burden-s267-score`.
- **19 Dec, 09:58:** stage 259 on CREATE (session 097eb1a4): 36 of 90 blocks at 09:45, 4.0–4.5 hours a block with ten
  trainers on the one A100 (.73 s a step, Run:ai's pace with five; the 6-hour estimate of 01:18 was wrong), so the
  training should end about 10:30 on 20 Dec, inside the first job. Interim scorings at 60,000 and 80,000 steps
  (described; rule R259 unread): complete 6 of 10 at both, the same six as at 40,000 (s6, s7, s8, s10, s14, s15);
  holds 5, then 4 (s14's linear reading fell). Seeds 9, 11, 12, 13 unmoved. Gates G1, G2, G4 pass on the 30 blocks
  scored. The interim loop runs on.
- 19 Dec 13:07 finding 9 and paper/CLAIMS.md A1 reworded (the user: "Reword them", after stage 262's checks B and R):
  ADNI's held-out width at 2 mm is about 25 without the 3 near-twin pairs (raw TwoNN 22.8–24.2; W_0 24.7, band 20–31
  across the curves' curvature conditions) and may be nearer 18 (few-direction worlds, 15–25); was "at most about 15
  … may be nearer 10". Both keep a "Corrected 19 Dec" note; rows 242 and 244 point to the checks. The paper's .tex
  drafts do not quote the width.
- **19 Dec, 13:07.** Stage 267's watcher restarted (desktop 2861382a). The first one had marked 11 of the 12 jobs
  failed at 09:44–09:55, because Run:ai's describe said "Failed" while each job's pod trained on; it would not have
  scored. `wait_s267.sh` now reads a job as running while any pod of it runs and wants a terminal phase three polls in
  a row. All twelve jobs train, none restarted; R should end about 14:15, W and V 17:50–19:05, K 19:00–20:00, the
  rules about 21:00–22:00.
- **19 Dec, 13:23:** stage 261 amended before any ADNI read (session 42dec8a5; asked "Close stage 261 as stopped, or amend it to read only what curvature cannot give?", the user said "amend it"). Amendment A1 in its NOTES.md: one margin, .025, on the side curvature cannot reach; R1 "the training adds", R2 "complete", R3 "cleaner than CCA", otherwise "not decidable". Gate G0 now checks the margins file A1 rests on. Code and tests changed; the submission still needs the user's word.
- **19 Dec, 13:58:** stage 259 on CREATE (session 097eb1a4): 46 of 90 blocks, still 4.1–4.5 hours a block. Interim
  scoring at 100,000 steps (described; rule R259 unread): complete 6 of 10, the same six since 40,000 steps; holds 2
  of 10 (s8, s15), because the linear reading of all six complete codes falls from 60,000 steps on while their kernel
  reading stays (.69–.81). Seed 13 is near the line for the first time (.38 / .43); seeds 9, 11, 12 unmoved.
- **19 Dec, 14:26:** stage 261 submitted (session 42dec8a5; the user: "Submit it"): burden-s261, one CPU job (32 cores), under amendment A1; running on dgxa100-d, G1 and G4 passed and the voxels are loaded. wait_s261.sh fetches the report and the rules text.
- **19 Dec, 16:52:** stage 271 (desktop session a2ff1eda; the user: "can you implement this from codex", Codex's
  pairwise-intersection experiment on stage 171's parcel codes). Rules 16:05, before any bank result. Gate G271 on
  oracle inputs: the heads (InfoNCE plus an alignment term) pass, 111 of 120 pairs; linear CCA fails, 92 of 120 (it
  leaks a one-parcel factor at .10–.16 on curved inputs), so CCA is not read further. The C, P, n and m arms run on
  the PC's GPU with 12 CPU workers (`causal/stage271/run_rest.sh`), until about midnight; heavy PC jobs will slow it.
- **19 Dec, 20:44:** stage 259 on CREATE (session 097eb1a4): 56 of 90 blocks, 4.1–4.3 hours a block. Interim scoring
  at 120,000 steps (described; rule R259 unread): complete 7 of 10 (seed 13 gained: .26, .38 / .43, .71 / .72 at
  80,000, 100,000, 120,000; none lost), holds 1 of 10 (s15). The trainer's linear readouts of every factor fall from
  60,000 steps on (lesion volume .79 to .67, temporal .95 to .68); the kernel reading of burden's parts stays
  (.72–.80). Seeds 9, 11, 12 unmoved. That scoring took 2 h 43 min on the busy PC (11 min before).
- **19 Dec, 22:11.** Stage 267 read (row 267; `causal/stage267/NOTES.md`, "Results"). Every gate passes. No lever
  stops E512's memorisation alone. VICReg: no help (median drop .432 against .467) at large costs (held-out M −.11, a
  .667): pushing people apart is not what drives it. Early stopping (5,000 / 2,000 / 5,000 steps): reduces it, not
  enough (.206 against its own step 20,000's .384; M level, a more). Shared encoder: no help. Scan only (no residual):
  reduces it, not enough (.305), and gains anatomy (held-out M .276 / .231) and seed agreement (.966). The E512 rerun
  (K20) drops .384 against .467: one run's drop is about as noisy as rule B's margin. Rows 248, 249, the oldest
  uncited, moved to `HANDOFF_verdicts.md` (HANDOFF would pass 80 KB).
- **19 Dec, 22:34.** Stage 272 claimed (22:13), rules written (about 22:20) and built (row 272;
  `causal/stage272/NOTES.md`): stage 267's R runs (scan only) scored at their checkpoints every 2,000 steps and at the
  step stage 267's early-stopping rule picks; no training. R's validation curve is flat from about 4,000 steps, so the
  rule picks 8,000–16,000 steps, not 2,000–6,000 as it did for E512. 29 tests pass; the dry run passes. Not submitted:
  one CPU job awaits the user's OK.
- **19 Dec, 22:43.** Stage 272 submitted (the user: "Submit it"): `burden-s272`, one CPU job, running from 22:38. Seed
  42's curve is lowest at step 8,000. Exports take about 85 s each, so the scoring should end about midnight;
  `wait_s272.sh` (PID 3588822) copies back the aggregates and reads the rules.
- **19 Dec, 23:02.** Stage 273 built (a desktop session forked from 2861382a; the user: "can you also test this", on a pasted
  hybrid design: C's higher-resolution feature extractor on the scan alone, its map averaged to 6³, flatten, 512 units).
  Rules 22:40, before any code. Arm H is stage 267 R's job with E's four convolutions replaced by C's backbone (465,762
  weights against 427,184, but 7.8 times the multiply-adds); read against R with stage 267's rules. 17 tests pass, the copy
  check passes (the flag off trains exactly as stage 267's copy; the export equals the trained network) and the dry run
  passes. Three V100 jobs (`burden-s273-h-s{42,1,2}`, about 8–11 hours each) and one CPU scoring job wait for the user's OK.
- **19 Dec, 23:58:** stage 271 read (desktop session a2ff1eda; rules 16:05, `causal/stage271/NOTES.md`). Gate: the
  heads (InfoNCE plus 10 × alignment, \|S\| + 1 units) pass on oracle inputs, 111 of 120 pairs; CCA fails. R271: the
  heads do not recover stage 171's codes' intersections (a_all .55–.65; a_U at most .50 in 4 of 5 seeds, seed 170
  exactly on the line). They lose sulcal's weak own part and keep about .1 of g09's own ventricle and burden (post hoc:
  neither borderline factors nor content the other blocks hold). R271p: nor the scan components' (7 of 120). R271n
  holds at 1,121 subjects; R271m: does not survive remixing. Row 251, the oldest uncited, moved to
  `HANDOFF_verdicts.md` (HANDOFF would pass 80 KB with row 271). Pairwise intersections on ADNI codes (Codex's
  priority 4) would need their own rules and the user's OK. The PC's GPU and CPUs are free again.
- **20 Dec, 00:10.** Stage 273 submitted (the user: "Submit it"). The first submission (19 Dec 23:53) was refused at
  creation by Run:ai's admission webhook ("failed calling webhook anyworkload-controller.runai.svc … context deadline
  exceeded"; pods 0/-, nothing ran), unlike 19 Dec's false "Failed" with a running pod. `resubmit_s273.sh` checked that
  nothing ran, deleted only the three refused jobs and resubmitted them at 23:59. All three train on V100-32GB at 1.5 s a
  step, each log naming the hybrid (465,762 weights, 13,824 → 512); done about 09:00, rules about 10:00 (`wait_s273.sh`, PID
  3618195).
- **20 Dec, 00:23.** Stage 272 read (row 272; `causal/stage272/NOTES.md`, "Results"). Every gate passes. Scan only
  with early stopping still memorises: median drop .180 (stops at 8,000 / 16,000 / 8,000 steps) against E512's .467
  and its own step 20,000's .305; it reduces it, not enough, with anatomy gains against E512 (held-out M .281 / .232)
  and none lost against step 20,000. No checkpoint, even step 2,000 (.047), has every seed under d*.
- **20 Dec, 09:49.** Stage 259 read (session 097eb1a4; row 259; `causal/stage259/NOTES.md`, "The reading"). All 90
  blocks were done at 09:04 (74 on CREATE in 32 hours, one start; its follow-up job trained nothing). The watcher
  scored 09:06–09:34; the 270 copied files have CREATE's sha256. Gates G1–G4 pass. **Rule R259: C4 stands, with both
  controls. 7 of 10 complete at 200,000 steps on 20,000 subjects (linear 0 of 10),** against 4 of 10 at 20,000 steps
  and the reference's 6 of 10. Described: the three failures lack burden's own part and never moved; the codes pass
  their best (linear readouts fall from 60,000 steps, other factors' own parts from 140,000); no memorising; 7 of 10
  leaves a rate of .9 possible (7.0%). Draft A of C4 is in the notes with its numbers; `paper/CLAIMS.md` is not
  edited. By the rules nothing more is trained. The two Run:ai jobs stay suspended and the stage's tree stays on
  CREATE's scratch (47 GB) until the user says. Run:ai's login on aicheadnode has expired (the user's to renew).
- **20 Dec, 10:23.** Stage 273 read (row 273; `causal/stage273/NOTES.md`, "Results"). It finished at 07:48 (training
  23:59 to 07:28, one pod each). Every gate passes. **Not decided at three seeds.** The hybrid (C's backbone averaged
  to 6³, flatten, 512 units) on the scan alone memorises like R (median drop .278 against .305) and its seeds agree
  like R's (a .962 against .966). It reads a little more anatomy (held-out M +.012 whole, +.020 own; both intervals
  above 0, both under rule A's .03, so unresolved). As expected. Described: every H seed reads more than every R seed
  on both tables; of H's gain over E512 (+.061 / +.064), dropping the residual channel gives +.049 / +.043. Row 253,
  the oldest uncited, moved to `HANDOFF_verdicts.md` to keep HANDOFF under 80 KB.
- 20 Dec 10:25: stage 274 built (desktop session 2861382a): scan-only E512 with a smaller readout, G (2 × 2 × 2 averages
  to 3³, then one linear map) and S (one network shared by every cell, then the average). Copy check, check96, 17 scorer
  tests and a dry run of `submit_s274.sh` pass. A writer outside this session added scripts to the folder at 10:19; this
  session's scorer replaced theirs at 10:20; the user kept this session's scorer ("Keep yours, redo tests"), tests redone.
  Nothing submitted. Row 254, the oldest uncited, moved to `HANDOFF_verdicts.md` to keep HANDOFF under 80 KB.
- 20 Dec 10:33: stage 274 submitted on the user's "Submit it": six V100 jobs `burden-s274-{g,s}-s{42,1,2}`, all
  training by 10:28 (0.86–1.4 s per step); watcher `wait_s274.sh` PID 3854150 scores and reads the rules when they finish.
- **20 Dec, 10:58.** Stage 273 check P (post hoc; the user: "Run the check", on whether the near-twins could affect
  memorisation). Rules written 10:44 in `causal/stage273/NOTES.md`; one CPU job, `burden-s273-pairs`, 10:53–10:56; read
  10:57. Gates pass (check B's 5 pairs found again: 3 new–new, 2 train–new; stage 273's values reproduced to 1.9e-14).
  **Rule P: not moved.** With one person of each pair taken out of the 431 new people (5 removed), every seed's own-part
  drop moves by under .01 (largest .0096, R seed 1); 16 of 18 seeds lie inside the range that removing 5 random new
  people gives; no word of rules M or B changes. The changes go both ways (10 up, 7 down), so the two new people
  whose twin was trained on did not visibly lower the drop. Not done: anatomy without the near-twins.
- **20 Dec, 12:40:** stage 275 (desktop session a2ff1eda; the user: "yes drop the residual and retrain", after stage
  271). Stage 171's untied parcel encoders retrained with `--no-residual` (the residual channel read as zeros, so each
  encoder sees its parcel's scan alone, from stage 171's start). Rules 12:40 in `causal/stage275/NOTES.md`: R275a
  (do the blocks hold only what their scans show; stage 171 has 10 extra entries per seed), R275b (stage 271's
  pairwise heads on the new codes). PC smoke passes; five jobs on CREATE (`s275`, array 39417718), queued because
  every A100 there was in use; `causal/stage275/wait.sh` copies back and scores on the PC. Row 255, the oldest
  uncited, moved to `HANDOFF_verdicts.md`.
- 20 Dec 17:10: stage 276 built (desktop session 0343c0f4): scan-only E512 (stage 267's R; E512 never used TailCode)
  trained on ADNI plus stage 246's 3D-FLAIR AMIGO people, at 2 mm (A2) and at 1 mm with a fifth convolution (R1, A1).
  The copy check (`check_copy276.txt`: off equals stage 267's copy, resume equals an unbroken run, the threaded loader
  gives identical tensors, the fifth convolution gives 6³), 9 tests and dry runs of `submit_prep276.sh` and
  `submit_s276.sh` pass. Nothing submitted: the prep job and nine V100 jobs wait for the user's OK.
- 20 Dec 17:31: stage 276's prep submitted on the user's "Prep, then training": `burden-s276-prep` (CPU, Run:ai);
  watcher `wait_prep276.sh` PID 4024747 (AUTO_TRAIN=1) submits the nine V100 jobs with `submit_s276.sh` if gates N
  and O pass and the kept count gives equal passes at 48,000. 17:33: gate N passes, as stage 262's check D found:
  16 within-extra pairs (SABRE 14, POPPY 2; 5 byte copies; T1 r .93–1.00), none with an ADNI person, nearest other
  pair r .708; 1,549 of 1,565 kept. Row 258, the oldest uncited, moved to `HANDOFF_verdicts.md`.
- 20 Dec 17:55: stage 277 (desktop session 3013c03b; the user: "can you train a model like e512 (without tailcode or
  residual inputs) on the synthetic data to see if the architecture change would improve the outcomes as compared to
  the old synthetic encoder?", then chose "8 and 10 units"). Stage 267 R's network (E's encoder on the scan alone, no
  TailCode, no prediction term) trained with the frozen recipe's data pipeline on the main bank: E8 (8 units, seeds
  6–15) against stage 76 B, E10 (10 units, seeds 66–75) against stages 85 and 97, read with stage 96's kernel rule.
  Rules 17:42 in `causal/stage277/NOTES.md`; gate C (smoke run, bundle against the network) and 13 tests pass. Twenty
  runs on the PC's 3090 from 17:48 (`train277.sh`, PID 4036062; about 5.5 h); `wait277.sh` (PID 4038725) runs
  `score277.sh` when they end. No cluster.
- **20 Dec, 18:20.** Stage 274 read (row 274; `causal/stage274/NOTES.md`, "Results"). All six V100 runs finished by
  17:52; `burden-s274-score` ran 17:52–18:10; every gate passes. G (2 × 2 × 2 average, then one linear map): reduces it,
  not enough (median drop .223 against R's .305, Δ_B +.082 against the .08 margin, about one rerun's size; anatomy
  level, agreement no different). S (one small network at every cell, then the mean): no help (drop .305; costs own
  anatomy −.043 and seed agreement, a .921). A smaller readout does not stop scan-only E512 memorising. Row 260 (the
  oldest uncited) moved to `HANDOFF_verdicts.md`; HANDOFF.md 78,289 bytes. Nothing committed.
- **20 Dec, 18:33:** stage 280 claimed (18:21), rules (18:24) and built (desktop session 2861382a; the user: "let's run
  scan-only, G's grid and early stopping on the adni dataset"). No training: stage 274's G runs kept every 2,000-step
  checkpoint, so the job exports all thirty and scores G_stop (stage 267's stopping rule) against E512, stage 272's
  R_stop and G's own step 20,000. G's validation loss keeps falling, so the rule picks 20,000 / 16,000 / 18,000
  (known before the rules); expected G_stop .18–.23, about R_stop's .180. 27 tests and a dry run pass; not submitted.
- **20 Dec, 18:39:** stage 280 submitted at 18:35 on the user's "Submit it": `burden-s280` (one CPU job) running from
  18:36; the first export took 107 s; `wait_s280.sh` (PID 4065419) copies back and reads the rules, about 20:15.

- Stage 282 reserved on the PC for Codex's scan-only E512 freezing experiment; renumbered from the Mac's stage 280 to avoid the collision. User authorised submission.
- **20 Dec, 19:15:** stage 281 claimed (18:32), rules (18:37), amendment A1 (18:45) and built (desktop session
  7cb2b6d1; the user: "can we find the best model over the last 2-3 days (e512 with early stoppping and scan only
  etc) and run a thorough readout comparison on it to an autoencoder? i want to see if any of the features that
  failed ont he autoencoder were in the contrastive model"). No training: stage 272's R_stop (scan-only E512 at its
  early-stopping steps) against stage 175's ae512, per feature, on every ADNI label we hold (FreeSurfer whole and own
  parts; stages 142, 146, 173 and 208's clinical labels, adjusted for acquisition), by stage 187's reader with stage
  260 W's wide grids, held out. Noise check N on the PC (three made-up worlds at ADNI's numbers, 18:45–19:13): false
  counts [0, 0, 0, 0, 0, 0], n95 = 0. 22 tests and a dry run pass; not submitted. Row 261
  (the oldest uncited) moved to `HANDOFF_verdicts.md`; HANDOFF.md 79017 bytes. Nothing committed.
- **20 Dec, 19:22:** stage 281 submitted at 19:18 on the user's "Submit it": `burden-s281` (one CPU job) running
  from 19:19; its checks pass and the ten codes load (1,121 / 431 people). `wait_s281.sh` (PID 4088387) copies back
  and reads the rules, in about 1.5–4 h.
- **20 Dec, 20:21:** stages 278 and 279 (desktop session 59d6bc17; the user: "let's do both. i want to find a more general rule for when
  these features disappear and show that it can happen to any localised feature"). **278** (no training; rules 18:15,
  read 18:33): stage 96's kernel readout kept per own part for 124 existing codes. Not one factor (T1: 6 of the 16 primary
  incomplete codes do not lose mainly burden), but three: over all 70 incomplete codes the lost direction's largest share is
  burden's in 41, sulcal's in 19, the ventricle's in 10, never another part's. Those are the three parts whose own noise
  changes the scan least (image effect E: burden 0.89 / 2.21, sulcal 26.5 / 102, ventricle 102 / 29; the others 91 and up);
  rank correlation of E with the mean loss −.96 over the seven parts (T2b: loss follows image effect), against −.75 for
  the extent in voxels. **279** (rules 18:58): the first design (raise burden, lower another part) failed its own gate:
  lesion radius 0.15 redraws 36% of subjects. Amendment A1 (19:13): leave burden, lower one other part to burden's E.
  Five banks built on the PC and gated (19:14–20:20): only S1 passes (sulcal × 0.05; E 0.83 / 2.99; own part read from
  the scans at .56 / .77). Sulcal at a third of burden's E reads .25; temporal .18–.19 and the ventricle .35 at burden's
  E (hard edges: a few voxel flips), and lowering a parent hides its child's own part (burden's read falls to .52 when
  the ventricle is lowered). The failed banks' folders were removed (records in `causal/stage279/gates/`). A2 (20:09):
  the main bank at 8 units on CREATE as a same-cluster reference. Built: job, copy, submit, wait and scoring scripts;
  14 tests, a 20-step PC run through bundle and readout, and a dry run pass. 30 runs (three A100 jobs on CREATE) wait
  for the user's OK; nothing copied to CREATE, nothing submitted. Rows 257 and 263 (the oldest uncited) moved to
  `HANDOFF_verdicts.md`; HANDOFF.md 78,391 bytes. Nothing committed.
- **20 Dec, 20:45:** stage 280 read (row 280; `causal/stage280/NOTES.md`, "Repair" and "Results"). The job ran
  18:36–20:32 and every gate passes. Scan only, G's coarser grid and early stopping together reduce E512's
  memorisation, not enough: median drop .231 against E512's .467, no better than stage 272's R_stop (.180; the grid is
  no help) or G's own step 20,000 (.223; early stopping is no help, since the rule stops at 16,000–20,000). G's drop is
  .041 at 2,000 steps and rises from there. At 18:37 a Codex deploy from the Mac (its stage 282, numbered 280 then)
  overwrote `NOTES.md`, `score280.py`, `submit_s280.sh` and `wait_s280.sh` in `causal/stage280/` on the PC. The cluster
  job was unaffected, but the watcher stopped at its end (20:33) before copying back. The four files were rebuilt from
  the session transcript and the cluster's copy (checksums as built); Codex's copies are kept in
  `causal/stage280/codex_copy_1837/`; the watcher was run again, and the rules read at 20:42. Nothing committed.
- **20 Dec, 20:52:** stage 281 read (row 281; `causal/stage281/NOTES.md`, "Results"). `burden-s281` ran 19:19–20:44 and
  exited 0 once; every gate passes (R exact to six places; n95 = 0). Rule F over 661 features: contrastive only 6,
  autoencoder only 1, both read 341, neither 264, unresolved 49, so "yes" both ways. R_stop reads, and ae512 fails: the
  left SLF's FA (.185 vs .098), the right temporal pole's thickness (.154 vs .076) and four own parts (mid-anterior
  corpus callosum, right lateral occipital volume, right thalamus, left paracentral thickness; .12–.14 vs .05–.07).
  ae512 reads, and R_stop fails: the right insula's volume as an own part (.136 vs .085). Described: ae512 fails 309
  features, R_stop reads 45 of them at .10 or more; R_stop reads more on 73% of features, most on ones both read (fourth
  ventricle .721 vs .479); the kernel step takes its sharpest, most shrunk setting in every fit, so the reads are the
  ridge reads. FreeSurfer's table has 253 measures, not the rules' 254 (a slip in the text). HANDOFF.md 79,723 bytes.
  Nothing committed.
- **20 Dec, 21:20:** stage 279 submitted and stage 283 claimed (desktop session 59d6bc17). **279:** the user's OK at 20:33 ("Submit them"). Bank S1
  (6.8 GB) and the main bank's two missing training residual arrays went to CREATE scratch, sha256 identical on both sides
  (20:34–20:38). Test job 39426545 (20:39) and training jobs 39427197–39427199 (21:01) are queued on `biomed_a100_gpu`. The
  queue is long: 72 jobs pending there at 20:57 and the test job's expected start is 23 Dec 22:20. `sprio` shows priority
  is the partition's constant plus waiting time (fair share under 10 of 10,000), so I queued the training jobs at once
  instead of after the test job; if the test fails they are cancelled. The other GPU partitions are busier (`gpu`: 376
  pending). **283** (claimed 20:41, rules 21:06): a second local feature for 279's question. The main bank plus a second
  lesion-like spot driven by latent column 3, which the bank's sampler drew and the renderer never used; nothing else
  changes, so the bank is checked voxel by voxel against the main bank. Two doses: spot above burden (H) and below (L).
  Tried first and dropped: drawing the left–right factor as the spot (the changed anatomy lets the generator accept a
  candidate it rejected, so latents differ). Spot radius 0.09, because at 0.1 seven subjects have no room. Sizing on 60
  subjects: gain 1.0 gives 3.5 times burden's image effect, 0.25 gives 0.38. Banks H and L are being built and gated on the
  PC. Nothing of 283 is trained or copied. Rows 264, 265 moved to `HANDOFF_verdicts.md`; HANDOFF.md 77,167 bytes. Nothing committed.
- **20 Dec, 22:04:** stage 283's gates (desktop session 59d6bc17; nothing trained). Banks H (spot gain 1.0) and L (gain 0.275)
  were built on the PC (21:16–21:52) and both pass K1–K3. K1: every subject's latents and lesion records equal the main
  bank's, none redrawn, and the only voxels that differ lie within 4.9 voxels of the spot. K2: the spot's image effect is
  2.77 / 7.03 in H (ρ 3.10, above) and 0.38 / 0.97 in L (ρ 0.43, below); burden's is the main bank's 0.89 / 2.21. K3: the
  spot's own part reads .81 / .84 in H and .71 / .79 in L; burden's .61 / .68. Written before training: in L the spot
  is the weaker by image effect but the easier to read, so L tells "smallest image effect" from "hardest to read".
  Scripts for CREATE are derived from stage 279's (9 and 11 units, eight factors); 19 tests, a 20-step PC run through
  bundle and readout, and a dry run pass. **CREATE's scratch is at 197.3 of 200 GB** (22:03): the two banks (14.4 GB)
  do not fit until something is removed there, which is the user's choice (the 20,000-subject bank's copy is 42.3 GB).
  Stage 279's four jobs are still pending (30 runs need about 0.5 GB). Waiting for the user's OK for 283's 40 runs.
  HANDOFF.md 77,664 bytes. Nothing committed.
- **20 Dec, 22:52:** stage 283 submitted (desktop session 59d6bc17). The user's OK at 22:43 ("Delete it, train") covered three
  things. (1) **Deleted on CREATE scratch at 22:45: `bank_causal_nofield_fixedpos_n20k`** (42.3 GB, the copy stage 259
  trained on; stage 259's notes left clearing it to the user). Before deleting: the original on Run:ai
  (`/nfs/home/nglazman/crl-2/…`) has the same names and sizes, and the sha256 of its small files and of the first and
  last 64 MB of each large array equal the copy's; no queued or running job read the copy (stage 279's four, and two
  of stage 275 on the main bank). A stage that needs the 20,000-subject bank on CREATE again must copy it from Run:ai.
  Scratch use 197.3 → 155.0 GB. (2) Banks H and L copied to CREATE, sha256 identical (22:45–22:50). (3) Jobs
  39430462–39430465 queued at 22:51: H and L at 9 and 11 units, seeds 6–15. Queue estimates at 22:51: stage 279's
  training jobs 23 Dec 09:40–21:40; 283's not yet estimated. Both stages' `wait.sh` are running on the PC.
  HANDOFF.md 77,905 bytes. Nothing committed.
- 21 Dec 00:50: stage 277 read (desktop session 3013c03b). The twenty PC runs ended 00:18 (none rerun) and
  `wait277.sh` scored them 00:19–00:34. Gates G, T, L pass. Rule A unresolved: 8 of 10 E8 codes complete (linear 8)
  against the recipe's 6 of 10. Rule B wide codes stay complete: 10 of 10 E10 (linear 8 of 10). The answer as it
  stands; C4 untouched. Results in `causal/stage277/NOTES.md`, row 277 in section 8. HANDOFF.md 78,795 bytes. Nothing
  committed.
- **21 Dec, 02:19:** stage 279's test job passed (desktop session 59d6bc17). Job 39426545 ran 02:14:52–02:16:59 on
  arc-hpc-comp204 (A100 80 GB): bank S1, 8 units, seed 6, 200 steps, DONE. Its run was copied into the scratchpad and
  bundled and read on the PC (same `model.pt` checksum, 1,000 rows, 8-unit code, seven factors; incomplete at 200
  steps, as it should be). It started 5.6 h after it was queued, against an estimate of 23 Dec: short small jobs fill
  gaps. The seven training jobs stand, all pending: stage 279's 39427197–39427199 (expected 23 Dec 05:30–09:40) and
  stage 283's 39430462–39430465 (expected 23 Dec 17:30–22:40). Nothing is scored yet.
  HANDOFF.md 78,835 bytes. Nothing committed.
- **21 Dec, 08:05:** stage 275 read (desktop session a2ff1eda). Five CREATE runs finished 18:19–02:47; `wait.sh`
  scored them by 05:18. R275a: the blocks hold only what their scans show (0 extra entries per seed, stage 171 10).
  R275b: unresolved (a_U ≤ .50 in 3 of 5 seeds). g09's block is under-trained (ventricle .32 only). Readings in
  `causal/stage275/NOTES.md`; row 275 updated.
- 21 Dec 08:10: stage 284 (desktop session 3013c03b; offered "Run ten more 8-unit seeds on the PC to settle rule A?"
  after stage 277's reading, the user answered "Run ten more seeds"). Claimed 08:00, rules 08:01 in
  `causal/stage284/NOTES.md`: seeds 16–25 of stage 277's E8 command, read with its ten by rule A2 (17–20 of twenty
  reliable, 16 unresolved and left so, ≤ 15 no reliable change). Gate C (`check284.sh`) and 15 tests pass. Ten runs
  on the PC's 3090 from 08:05 (`train284.sh`, PID 207898), sharing the GPU with another session's stage 275 job;
  `wait284.sh` (PID 208165) runs `score284.sh` when they end. No cluster. HANDOFF.md passed 80 KB with the new row:
  row 266, the oldest uncited, moved verbatim to the top of HANDOFF_verdicts.md (section 8 now keeps 267 on);
  HANDOFF.md 77,772 bytes. Nothing committed.
- **21 Dec, 08:25:** stage 275 post hoc on g09 (`causal/stage275/posthoc/g09/`, PC, 15 min). g09 alone, 5,000 steps:
  with stage 275's 31-neighbour batches it stalls (cross-view r .19); with near-random batches it learns ventricle
  in both scans (cross-view r .96); with the residual and 31 neighbours it is as slow at 5,000. The brake is the
  own-code hard-negative batching on a parcel with few factors.
- **21 Dec, 08:45:** stage 285 (desktop session a2ff1eda; the user: "Set it up"). Stage 275 retrained with random
  batches (`--code-neighbours 1999`), after stage 275's post hoc traced g09's stall to its 31-neighbour batches.
  Rules 08:25 in `causal/stage285/NOTES.md` (R285g: does g09 train; R285a: local; R285b: the pairwise heads), amendment
  1 at 08:40 (no rule change). Five jobs on CREATE (`s285`, array 39443507); `wait.sh` copies back and scores. Also a
  correction in stage 275's notes: its 15 pairs with g09 were not readable, so R275b scored 105 pairs.
- **21 Dec, 08:45:** stage 286 (desktop session a2ff1eda; the user: "can we run a comparison of the regional encoders
  vs the general best encoder?"). The regional parcel codes (stage 275's; stage 285's added when they land) against
  stage 277's E10 and E's network at 128 units (G128, the regional width; five PC runs after stage 284's training),
  all read with stage 96's kernel readout. Rules 08:32 in `causal/stage286/NOTES.md`; gate G passes; `run286.sh`
  trains and scores.
- **21 Dec, 10:05:** stage 287 submitted (desktop session 7cb2b6d1; the user: "can we also test for any features that
  the contrastive modle has that the autoencoder doesnt? iw ant to see where those features localise to as well",
  and, for the submission, "submit this job without asking me"). Label-free: stage 219's G both ways between R_stop
  (stage 272) and ae512 (stage 175), split into directions, the top three mapped onto the scans by voxel-wise r and
  named by FreeSurfer and the clinical labels. Rules 08:50 in `causal/stage287/NOTES.md`. Null check N on the PC: m =
  .03 and θ = .05 (both floors bind), P passes 20 of 20, N0 "no difference" 50 of 50. One CPU job `burden-s287` on
  Run:ai; `wait_s287.sh` copies back the aggregates (`score.json`, `maps.npz`) and reads the rules.
- **21 Dec, 10:20:** stage 287 read (desktop session 7cb2b6d1). `burden-s287` ran 10:06–10:11; gates pass. Both
  ways yes: G_R = +.129 (R_stop holds content ae512 does not predict) and G_A = +.171 (ae512 holds more that R_stop
  does not predict). n_C = 16 and n_A = 15 of 20, not the expected 1–4: R_stop's lead is spread thinly over most of
  its top 20, ae512's sits in a few strong directions. R_stop's own part maps faintly (peak |r| .13–.23, most in the
  midline fluid behind the third ventricle), is not acquisition, and labels name little of it (post hoc beyond
  chance: left cingulum MD r +.25, inferior temporal volume −.24; a CSF amyloid r of −.33 on 76 people is chance).
  ae512's own part is FLAIR cortex-against-white-matter brightness and where edges lie. The figures' label lines
  rank by z (post hoc). Details in `causal/stage287/NOTES.md`.
- **21 Dec, 11:10:** stage 279 read (desktop session 59d6bc17). Its three jobs ran on CREATE 04:11–10:48 (A100, 3 h 18 min
  each; G1 passes on 30 runs). R1 the loss moved to sulcal (share .99 in all ten 8-unit codes of S1); R2 lost at either
  width (0 of 10 complete at 10 units; sulcal's own part reads −.10), so not the matched-width failure; R3 the share
  rose (.16 → .99); R4 holds for the smooth feature only. At equal image effect and supervised readability the recipe
  reads burden in 20 of 20 codes and sulcal in none. Post-hoc: burden reads .69 in S1 against .55 for the same seeds on
  the main bank. **Arm M's ten checkpoints are byte-identical to stage 76 B's** (Run:ai, 26 Nov): the frozen recipe is
  deterministic to the bit across the two clusters' A100s, so a same-seed reference arm on CREATE is a copy, not a
  sample. Stage 283's four jobs are still pending. Row 267 moved verbatim to `HANDOFF_verdicts.md`.
  HANDOFF.md 77,652 bytes. Nothing committed.
- **21 Dec, 11:45:** stage 288 built (desktop session 11a281fe): E512's best setup (stage 272's R_stop) at 256 to 8
  units beside the autoencoder at 512 to 8. Its check, 14 tests and a dry run pass; the dry run stops at Run:ai's
  expired login. Nineteen V100 jobs wait for the user's OK. HANDOFF.md 77,760 bytes. Nothing committed.
- **21 Dec, 11:27:** stage 289 claimed, its rules written and built (desktop session 7cb2b6d1; the user chose the bent-copy control after stage 287): R_stop's own codes bent by stage 249's flows on their top 20 and read by stage 287's measure. Rule B asks whether, at the bend that matches the real curved lead (+.129), the straight lead is clearly above its real +.132. 15 tests pass; the pilot sets the bend worlds' γ_A to 2; null check N (N_B 30, P 20) runs on the PC. The CPU job waits for it and the user's OK. HANDOFF.md 78,689 bytes. Nothing committed.
- 21 Dec 11:57: stage 276 read. **2 mm: the AMIGO people reduce scan-only E512's memorisation, not enough** (A2 at
  48,000 steps partly memorised, median own-part drop .209 against R's .305; at 20,000 .120). **1 mm: no help at
  equal passes** (A1 at 48,000 memorised, .295 against R1's .345, Δ_B +.050; at 20,000 .151, less). Longer training
  memorises more at both resolutions; anatomy costs nothing. The first rules output read nothing: the scoring job cut
  log lines to 240 characters, which hid gate E's kept-list checksum. The rules were rerun on the full lines
  (`rules_full.txt`; correction in the stage's NOTES).
- **21 Dec, 12:01:** stage 288 submitted after the user's Run:ai login ("Logged in, submit"): all checks passed again;
  nineteen V100 jobs (`burden-s288-c{256..8}-s{42,1,2}`, `burden-s288-ae`) each have a running pod; `wait_s288.sh`
  (PID 340728, started from memory) will submit the scoring job and read the rules. Nothing committed.
- **21 Dec, 12:40:** stage 286's early read (desktop session a2ff1eda; the user: "check the stage 286 results").
  G128's runs started at 12:20, four hours late (stage 284's training ran long), and go at 0.84 s a step, so they
  end about 17:00. `early286.sh` read the arms already on disk with the same reader and rules (added to the stage's
  NOTES before the read). Gate G passes again. **R (stage 275's regional codes) is not complete** (1 of 5; E10 10
  of 10). **Each holds what the other misses:** E10 reads ventricle (−.07) and burden (−.40) more; the regional
  code reads thickness more (+.08); the other four are level. G128 will say whether thickness's lead is width. R285
  waits for stage 285 (seed 166 running on CREATE since 12:12). HANDOFF.md 79,430 bytes. Nothing committed.
- 21 Dec 12:45: stage 290 submitted on the user's "Read early stopping" (desktop session 0343c0f4): stage 267's
  stopping rule on stage 276's saved checkpoints, read against stage 272's R_stop (2 mm) and R1_stop (1 mm); no
  training, one CPU job `burden-s290`, watcher `wait_s290.sh` PID 362178. Asked whether the 1 mm model used the best
  recipe: stage 276 used scan only but neither early stopping nor G's coarser readout; stage 280 had already shown G
  adds nothing to early stopping at 2 mm. Stops known before the job: R1 16k / 10k / 12k, A2 44k / 46k / 38k, A1 48k /
  48k / 46k. Row 268, the oldest uncited, moved to `HANDOFF_verdicts.md`.

- 21 Dec 12:53. Codex reserved stages 291 and 292 for cross-scan transfer and mixed-model anatomy. Mac numbers 290/291 conflicted with the PC's existing 290. Both submissions authorised.
- 21 Dec 12:56. Codex, user authorised both submissions. PC tests 8 and 5 pass. Run:ai burden-s291 finished, rule X similar (residual cross-scan R² .017 vs .032, D −.0148, interval inside ±.03). Checked aggregate collected. burden-s292 submitted 12:55, running.
- 21 Dec 12:58: stage 284 read (desktop session 3013c03b). Ten more 8-unit seeds (16–25) of stage 277's E8 trained on
  the PC 08:05–12:13 (stage 275's job shared the GPU, 2.0–2.1 h per run), none rerun; `wait284.sh` scored 12:15–12:52.
  Gates G, G2 (no value moved), T and L pass. Rule A2: 16 of 20 complete (8 of each ten; linear 16, the same codes),
  rate .56–.94, against R8's 6 of 10 (Fisher p = .38): unresolved, and left so (no more seeds). C4 neither reworded
  nor confirmed. Failures: s9, s11 and s17 lack burden's own part entirely; s16 misses in FLAIR only (.42 / .36).
  Unplanned lead, not read: the four incomplete codes have the four highest training InfoNCE in the last 2,000 and
  5,000 steps (not at mid-training). Row 284 updated, row 277 points to it; HANDOFF passed 80 KB, so row 271, the
  oldest uncited, moved to `HANDOFF_verdicts.md` at 12:57 (HANDOFF 79,307 bytes). Nothing committed.
- **21 Dec, 13:02:** stage 286 post hoc on burden (desktop session a2ff1eda; the user: "why is burden so low?";
  described, no rule). The regional code reads burden's value nearly as E10 does (.75–.85 against .87–.90). Its
  own part is 29% of burden; the rest follows from ventricle. The own part needs the lesion, which sits at a fixed
  site in g10 at g09's edge. g09's block carries only the cause (value .65–.70, own part 0). g10's block carries
  the lesion well in 1 of 5 seeds, and the whole code follows it. Corrected in the stage's NOTES: an earlier line
  said the lesion moves between parcels. HANDOFF.md 79,561 bytes. Nothing committed.
- 21 Dec 13:06: stage 284 amendment (desktop session 3013c03b). Offered "Test the late-loss lead on the recipe's ten
  stored logs, with a rule written first?", the user: "Test it here". Stage 88 (27 Nov, rule O) had read the same logs
  with the same measure, so no rule was written and no stage claimed: described only. With the kernel verdicts, R8's
  late loss puts three of its incomplete codes (s9, s7, s14) highest and the fourth (s8) lowest of the ten in every
  late window (last 2,000 steps: U 18 of 24, random order .11). Not a general check; it may hold for E's network only,
  which only new E8 seeds could test (none run). Withdrew stage 284's sentence that R8's logs were unread; row 284
  corrected (HANDOFF 79,756 bytes). Nothing committed.
- 21 Dec 13:30: stage 290 read, every gate passes. **With scan only and early stopping, the AMIGO people give no help
  at either resolution:** 2 mm A2_stop median drop .224 against R_stop's .180; 1 mm A1_stop .290 against R1_stop's
  .294; all memorised. Early stopping barely moves the 1 mm codes (R1 .345 → .294, stopped at 10,000–16,000). At 1 mm
  the AMIGO people add a little held-out anatomy (own M .282 against .258). Row 272, the oldest uncited, moved to
  `HANDOFF_verdicts.md`.
- 21 Dec 13:33: stage 289 (desktop session 7cb2b6d1). Null check N passes: m_B .0153; the bend worlds give 2 false
  readings of 30 (≤ 3 allowed) and the missing-content worlds 20 of 20 "not a bend" (≥ 16 needed), so rule B will be
  read on ADNI. The user had said "Yes, submit then" (11:52) and renewed Run:ai's login (11:54, "Done"). burden-s289
  (CPU) submitted 13:28, running on dgxa100-d; wait_s289.sh watching. Row 289 updated. Nothing committed.
- 21 Dec 13:39. User requested intermediate saves and resubmission of stage 292.
  Seven tests passed locally and on the PC, including exact recovery after interruption.
  Run:ai accepted burden-s292-r1, one CPU pod running. Checkpoints and the partial
  anatomy report stay on the cluster. Original reached 633/661. Separate collectors
  preserve both final reports. Rules unchanged.
- 21 Dec 13:45: stage 289 read (desktop session 7cb2b6d1), every gate passes. **R_stop's lead over ae512 is not a
  bend of this kind:** the bend of R_stop's own top 20 that gives the curved reader the real lead (γ* 1.85) gives the
  straight reader +.178 against the real +.132 (Δ +.046, margin .015; the second flows agree). ADNI's Δ lies among
  the simulated missing-content worlds, not the bend worlds. A bend this size spreads over as many directions as the
  real lead, so stage 287's flat spectrum alone could not tell them apart. Only smooth bends are ruled out. Rows 289
  and 287 updated. Nothing committed.
- **21 Dec, 13:47:** stage 286, the network (desktop session a2ff1eda; the user: "what about the encoder
  architecture? ... could it be something to do with that?"; no rule change). The parcel encoders are C's network:
  the recipe's backbone, a TailCode per parcel, InfoNCE alone with no prediction term, and no residual since stage
  275. On the whole brain that network loses burden's own part without the residual (stage 50, item 41). In the
  parcels too: with the residual, stage 171's g09 and g10 blocks read burden's own part at .42–.56 in every seed;
  without it, stage 275's read −.03 to .41. E10 is E's network and reads it from the scan alone. So stage 286's
  R against G10 confounds network with region. Recorded in stage 286's NOTES and, as a consideration after the
  rules, in stage 285's. HANDOFF.md 79,256 bytes. Nothing committed.
- 21 Dec 13:46. Stage 292 retry saved and verified the first 253 features on the cluster. Original log reached 635. Both reports pending.
- 21 Dec 13:56: stage 294 claimed (desktop session 7cb2b6d1; the user: "Labels from the lead"; 293 had just
  gone to session a2ff1eda). Comparison 3 after stage 289: R_stop's whole code split into the part ae512's code
  predicts (S, linear, cross-fitted) and the rest (U); stage 281's features re-read from each with stage 281's
  reader. Rule A: does S keep more than half of R_stop's FreeSurfer lead ("layout") or less ("content")? Rules
  in causal/stage294/NOTES.md. Row 273, the oldest uncited, moved to `HANDOFF_verdicts.md` (HANDOFF
  77,617 bytes). Nothing committed.
- **21 Dec, 14:12:** stage 293 claimed (13:53), its rules written (13:56) and built (desktop session a2ff1eda; asked
  "Set up a pilot that trains the lesion parcels' blocks with E's network?", the user: "Set up the pilot"). Stage
  277's E10 command, unchanged except for three things: a copy of the main bank masked to g10 or g09 (scan only),
  8 units, and random batches for g09. Five seeds each, read by stage 275's block reader against C's blocks (stage
  275's g10; stage 285's g09). Gate M passes, 7 tests pass, the smoke passes. `run293.sh` (PID in
  `causal/stage293/run.pid`) waits for stage 286's runs, then trains on the PC and scores (about 21:30 to 03:30).
  HANDOFF.md 78,597 bytes. Nothing committed.
- 21 Dec 14:24. Stage 292 retry anatomy checkpoint verified. Mixed minus best −.0168 [−.0231, −.0099], worse by the fixed rule. Both full runs pending (648 and 633 of 661).
- **21 Dec, 14:45:** stage 295 claimed (14:37) and its rules written (14:42–14:44; desktop session ba02715e; the
  user, after asking for an evaluation of the last days' stages and a more general paper story: "Write the rules").
  A feature-strength sweep: stage 279's sulcal bank at doses × 0.1, 0.2 and 0.4, between its × 0.05 (never learned,
  0 of 20) and the main bank's × 1, the frozen recipe at 8 and 10 units, seeds 6–15 (60 runs on CREATE; one more dose
  placed by a rule fixed now). R1 strength: at 10 units, when does sulcal's own part come in. R2 room: at doses where
  the 10-unit codes are complete, is the 8-unit code complete less often. R3: which part the incomplete 8-unit codes
  drop (sulcal's share of the lost direction). R4: "the loss is not burden's alone", "stays with burden" or not
  decided. Chance figures computed first (`causal/stage295/chance295.py`): R2 finds a main-bank-sized width effect
  in 43% of cases with one dose and 81% with two, so one dose alone reads "not decided". The two ends were counted
  from existing score files (no new readout). Stage 283 was still being scored and is unread by this session.
  Nothing built, copied, trained or submitted: each waits for the user's OK. Rules in `causal/stage295/NOTES.md`;
  row 295 added; next free number 296. HANDOFF.md 79,598 bytes. Nothing committed.
- 21 Dec 14:57: stage 288's watcher restarted (desktop session a9d51284; the user: "Restart the watcher"). PID 340728
  had marked six of the nineteen jobs failed after three "workload not found" answers from describe (13:37–13:43),
  though the list showed all running and their logs kept stepping; the scorer would have run without them. The
  fixed `wait_s288.sh` reads status from the list and never counts a job gone while its log grows: PID 445299, all
  19 running at 14:58. Details in `causal/stage288/NOTES.md`. Nothing else changed. Nothing committed.
- **21 Dec, 15:13:** stage 296 claimed (15:04) and its rules written (15:10–15:11; desktop session ba02715e; the
  user's story for the paper: "some factors get lost, and that can affect causal estimates for identifiability.
  Smaller features can be recovered via regional learning", then "Write the rules"). Does a region learn a weak
  local feature that the whole-brain code does not? Stage 283's weak-spot bank L, E's network (stage 277's
  command), seeds 6–15: the whole brain at 9 and 11 units against the scan masked to parcel g09 at 8 units, with
  31-neighbour and with random batches (40 PC runs). Sulcal × 0.05 was not used: it is spread over 15 of 16 parcels,
  so a region shrinks it with everything else. Sizing before the rules (`causal/stage296/size296.py`, labels, no
  code read): g09's scan shows the spot's own part at .77 / .79, g02's at .65 / .70, the whole scan .71 / .79
  (stage 283's gate); g09 also shows burden (.65) and the ventricle (.52). Reading A needs the whole brain "not
  learned" (0–2 of ten) at both widths and the same-command region arm "learned" (8–10); by chance at most 1 in
  2,000. If E's network learns the spot on the whole brain at both widths the bank is not a test, and one weaker
  spot (half the gain) is built by a rule fixed now. Stage 283's readings and stage 293's were not known (283's
  scoring was running; its output unopened). Nothing built or trained; each waits for the user's OK, and the PC's
  GPU is busy until about 03:30. Row 296 added; row 274, the oldest uncited, moved verbatim to
  `HANDOFF_verdicts.md` at 15:12 (HANDOFF.md 79,420 bytes); next free number 297. Nothing committed.
- 21 Dec 15:15: stage 294 submitted (desktop session 7cb2b6d1; the user: "Yes, submit then", given before null check N
  ended). Null check N passed at 15:09: at c_A 3, all 10 layout worlds read "layout" (φ .74–.81), and at q .1, all 10
  content worlds read "content" (φ .28–.34); none read the other kind. The tests, the checks and the dry run passed.
  burden-s294 (one CPU job) has run on dgxa100-d since 15:12, and wait_s294.sh (PID 457449) is watching. Row 294
  updated (HANDOFF.md 79,452 bytes). Nothing committed.
- **21 Dec, 15:14:** stage 296, after its rules: stage 283 was scored at 15:11 by its own session (59d6bc17, which
  writes its verdict); opened at 15:14 and counted with stage 296's bar from its `scores.json` (no new readout).
  The recipe on bank L holds the spot's own part in 1 of 10 codes at 9 units and 4 of 10 at 11 (burden 7 and 10);
  on bank H in 20 of 20. So for the recipe the weak spot is not reliably recovered by two spare units; E's network,
  which stage 296 trains, is still unknown. Stage 296's rules are unchanged; the note is in its `NOTES.md` ("Seen
  after the rules"). A picture of the design: `causal/stage296/design296.png` (the user's request).
- **21 Dec, 15:15:** stage 283 read (desktop session 59d6bc17). Its four jobs ran on CREATE 08:09–14:07 (A100; G1 passes on
  40 runs). R1: in L (spot at 0.43 times burden's image effect) the spot is the part lost (share .70 over nine
  incomplete 9-unit codes); in H (3.1 times) the reading is mixed (spot .00, burden .42, ventricle .34). R2 not decided
  by the rule as written; the spot's share does not overlap between the banks (.00–.02 against .34–.86). R3: the wider
  code is complete more often (2 of 20 at 9 units, 8 of 20 at 11; p = .032). Described: with eight factors the matched
  width is complete in 1 of 10 per bank and the method's width (11 = |C| + 3) in 5 and 3 of 10, against 6 of 10 and
  15 of 15 on the main bank. The method's pick was not run on these codes. No job of this session is left on CREATE;
  banks S1, H and L and 70 runs remain on its scratch. Row 275 moved verbatim to `HANDOFF_verdicts.md`.
  HANDOFF.md 78,365 bytes. Nothing committed.
- **21 Dec, 15:16:** for stages 295 and 296 (desktop session ba02715e), from stage 283's reading (session 59d6bc17; I changed
  none of their files). With the frozen recipe, bank L's spot is held (own part at .40 or more in both views) in
  1 of 10 codes at 9 units and 4 of 10 at 11: learned in some seeds, more often in the wider code, so not "a
  feature no code width recovers" under that recipe (stage 296 uses E's network, which this does not cover). Bank L
  and bank H stay where they are on the PC and on CREATE scratch; nothing of stage 283's will be removed.
- **21 Dec, 15:32:** stage 293 moved to Run:ai before any run. In another session the user asked "why is 293 running
  on the PC? can we run it on runai?" and had that session ask this one. `run293.sh` was stopped at 15:18 while it
  still waited for stage 286; nothing had trained. New files are `job293.sh`, `submit293.sh` and `wait293.sh`.
  Stage 267's trainer and the 36 repo files it imports are the same on the cluster, and so are the main bank's
  latents, cells and graph. A 40-step mock of the cluster layout passed, and the dry run passed. The submission (ten
  V100 jobs) waits for the user's OK. Rules unchanged; the move is recorded in `causal/stage293/NOTES.md`.
- **21 Dec, 15:31:** stage 296 built and its whole-brain runs queued (the user: "Build and queue", 15:16). The
  masked bank `bank_causal_nofield_fixedpos_s283l_g09` (bank L, zero outside parcel g09; stage 293's `mask293.py`
  unchanged, through `causal/stage296/mask296.py`): gate M passes, gate S passes (the supervised reader finds the
  spot's own part there at .77 / .79, bar .52). `run296.sh`, `bundle296.py`, `score296.py` and 14 tests of the
  rules; 60-step smoke runs of both commands end in DONE and bundle with the eight factors (numbers not read). One
  amendment before any run: every run keeps its evaluations' checkpoints (`--keep-checkpoints`, a save only),
  because the trainer's log does not read the spot. Queued at 15:30: `run296.sh train-w score` (PID in
  `causal/stage296/run.pid`) waits for stage 293's ten runs, then trains W9 and W11 (20 runs, about 7 hours) and
  reads them. Stage 286's training ended at 15:29, so my estimate is a start about 20:00 and a read early on 22 Dec.
  The region arms (Rn, Rr) are not started; they follow the whole-brain read. Nothing committed.
- **21 Dec, 15:47:** stage 286 scored at 15:32 and was read (`causal/stage286/NOTES.md`, "Readings"). The full read
  reproduces the early read exactly. G128, E's network at 128 units, is complete in 5 of 5 and within .05 of G10.
  Rule F128, at matched width, gives F10's words for all three parts: the whole brain reads ventricle (−.065) and
  burden (−.448) more, and the regional code reads thickness more (+.056, just above the .05 line). So no lead is
  only width. The answer stands: each holds what the other misses. R285 waits for stage 285. HANDOFF row 286
  updated; HANDOFF.md 79,667 bytes.
- **21 Dec, 15:38:** stage 297 read (desktop session 59d6bc17; the user: "Find the measure"; no training). Asked which stored
  measure of an own part's strength orders what the recipe learns across kinds. None does by the bar set (a factor
  1.25 between S1's sulcal, L's spot and burden): total change E is reversed; peak P (.060, .071, .082) and change
  per voxel V (.035, .054, .065) have the right order by smaller steps. Within a bank E, P and V each name the part
  held least (4 of 4 banks). **For stage 295 (session ba02715e; I changed none of its files):** sulcal at × 0.1, 0.2,
  0.4 measures E 1.64, 3.31, 7.34; P .071, .087, .117; V .038, .045, .056 (120 subjects; `causal/stage297/doses/`).
  Recorded before that stage trains (amendment A1): P says held in 3–7 of ten 10-unit codes at × 0.1 and 8–10 from
  × 0.2; V says 0–2 at × 0.1 and 3–7 at × 0.2 and × 0.4; E says 8–10 throughout. Stage 295's result decides between
  them or rejects both. Row 276 moved verbatim to `HANDOFF_verdicts.md`.
  HANDOFF.md 78,908 bytes. Nothing committed.
- **21 Dec, 15:50:** stage 285's queued seeds (168–170) prepared to move from CREATE to Run:ai, at the user's request
  ("same for stage 285", in another session). 166 and 167 keep running on CREATE. They go to A100s, so all five
  seeds and stage 275 share one GPU type. The code (280 files) and the main bank (24 files) are the same on CREATE and
  Run:ai. New files are `runai/job285.sh`, `runai/submit285.sh` and `wait2.sh` (replaces `wait.sh`; at the end it
  adds R285 to stage 286). A 40-step mock passed, and the dry run passed. Cancelling CREATE tasks 39443507_168–170
  and the Run:ai submission wait for the user's OK. Stage 286's 15:32 read is kept as `run/*_1532.*`.
- **21 Dec, 15:55:** with the user's OK ("Approve both"), both moves to Run:ai were made at 15:48. Stage 293: ten
  V100 jobs (`burden-s293-eg10/eg09-s166…170`), five started at once at 0.26–0.29 s a step, five wait for V100s;
  `wait293.sh` copies back and scores on the PC. Stage 285: CREATE tasks 39443507_168–170 cancelled (166 and 167
  still run there), three A100 jobs (`burden-s285-s168…170`) all started, `wait.sh` replaced by `wait2.sh`, which
  also re-scores stage 286 with R285 at the end. HANDOFF rows 285 and 293 updated.
- **21 Dec, 16:07 GMT, Codex.** Stage 298 launched on the PC at the user's request. Seven tests
  passed on both machines. All 40 bundles and 100 task pairs passed. Sensitivity passed (true
  spot omission gap +.09696 on, +.00068 off). Code estimates running with automatic reading
  after completion. Commands and process IDs in `causal/stage298/NOTES.md`.
- **21 Dec, 16:22 GMT, Codex.** Stage 298 complete. All 32,000 code fits and 800 controls present.
  Extra bias from weakening the spot when it confounds treatment was +.0547 / +.0533 at 9 units,
  +.0002 / +.0005 with the true spot supplied and +.0413 / +.0393 at 11. The off gap at 9 units
  missed equivalence in FLAIR. The Mac reproduced the paired intervals by direct resampling.
  Rules and readings in `causal/stage298/NOTES.md`. No training or commit.
- **21 Dec, 16:40:** stage 295 built and submitted to Run:ai's A100 nodes (the user: "can we run this stage on
  runai?", then "Build and submit", 15:47). Banks A10, A20, A40 (sulcal × 0.1, 0.2, 0.4; `build279.py` unchanged)
  built on the PC 15:48–16:33; all pass gates B0–B3: no subject redrawn, burden's image effect 1.007–1.009 of the
  main bank's, sulcal's 1.64, 3.31, 7.34 in T1 (1.8, 3.7, 8.2 times burden's), the supervised reader finds sulcal
  at .65, .70, .74. Each is on the cluster with 25 checksums equal. Twelve jobs of five trainers
  (`burden-s295-{a10,a20,a40}-{8,10}-{a,b}`), submitted 16:07, 16:26, 16:38. Two amendments before any run: Run:ai's
  A100s in place of CREATE (no rule changed; gate G1 says "on an A100"), and A10's jobs out before A20 and A40 were
  measured (B2's order read at 16:33, holds). State at 16:38: the three working A100 nodes full; one job
  (`a10-8-a`) training since 16:09 at 0.74 s a step (about four hours a job); the rest waiting. **Run:ai misreports
  today:** that training job is "workload not found" and absent from the list; A20's four are listed "Failed"
  ("issues with your connection to the cluster") with a pod waiting; two A10 jobs are "not found" with no log yet
  (waiting or lost). The watcher `causal/stage295/wait295.sh` goes by the logs, copies the runs back and starts
  `score295.sh` (scorer and 13 rule tests written before any result). The PC's disk is at 95% (9.9 GB free) after
  the three banks. Nothing committed.
- **21 Dec, 16:41:** HANDOFF.md had passed 80 KB (80,006 bytes) with stage 295's row updated: row 277, the oldest
  uncited row, moved verbatim to the top of `HANDOFF_verdicts.md`'s table (desktop session ba02715e).
- **21 Dec, 16:42:** stage 296's whole-brain runs are training since 15:35, not queued until the evening: stage 286's
  script had ended and stage 293's session moved its runs to Run:ai and ended its PC script, so
  `run296.sh`'s wait saw both scripts gone and the GPU free. W9's seeds 6–10 were at step 9,600 at 16:41 (0.41 s a
  step beside stage 295's bank builds). My estimate: the twenty runs end around midnight, then the bundles and the
  read (`causal/stage296/run/read.txt`). The region arms are not started. Row 296 updated.
- **21 Dec, 16:51:** stage 296's region arms chained behind the whole-brain read (the user: "Chain them", answering
  "Start stage 296's region runs tonight if the whole-scan read calls for them?"). `causal/stage296/chain296.sh`
  (PID in `chain.pid`, lines in `chain.log`) waits for `run296.sh train-w score` to end in a read, then starts
  `run296.sh train-r score` only if every gate passes and R3 is "the region arms are to be trained". It stops on
  reading C, a failed gate, an unread arm or a full disk, and starts nothing else. Tested on four stand-in reads
  before it was started. W9's seeds 6–10 were at step 10,900 at 16:52. No rule changed. Rows 296 updated.
- **21 Dec, 17:00:** stage 288: Run:ai moved `burden-s288-c256-s1` and `burden-s288-c128-s2` at 16:48, about 800
  steps from the end (reported by desktop session f6b2d08a). Both retrain from step 0; their loss lines equal the
  first runs' through step 750, so only time is lost. Seventeen jobs done or exporting; scoring expected about 22:00.
