# Claim list: "identifiable in theory, missed in practice" (ICML 2027)

Started 6 Dec 2026 (session multiview-crl-e0) as the first step of "freeze the claims and write". The source for every
number is `out/burden_feasibility_20261102/HANDOFF.md` (sections 1, 4–6, by stage). This file is a list to agree on,
not the paper text. `paper/EVIDENCE.md` is the ledger of the older draft (`draft.tex`, a different framing).

**Status:** FROZEN = the evidence is in and the claim can be written now. PENDING = waits on a running or proposed
stage. LIMIT = stated in the paper as a limit. DESCRIBED = reported as a description, because its rule was unresolved
or written after the values were seen. NOT CLAIMED = kept out of the paper's claims.

**Reading rule (the user's criterion):** completeness means read non-linearly (kernel ridge; both measures at least
.40 in both views, stage 96's rule). The linear hold rule is described, never a headline.

## Theory (section 5; draft `theory-matched-width-draft.tex`)

| # | Claim | Evidence | Status |
|---|---|---|---|
| T1 | Yao et al.'s two-view result is two certificates. Alignment makes the code a function of content at any width. Maximum entropy at the matched width makes it one-to-one, through a lemma that needs equal dimensions and an exact uniform density. | Draft §1.2; a reading of the proof. | FROZEN |
| T2 | With finite data the entropy step can fail at the matched width: entropy sees uniformity only at the batch's resolution, so a curve of well-read factors can stand in for the weakest factor's dimension. | An argument (draft §1.3), plus the bank's failures (C1, C3). In simulations S11–S13, whole views at the code's width are complete in only 0–3 of 6. **The Gaussian ranking account (S1) failed: every code was complete in every regime.** | FROZEN as an argument. The S1 account is NOT CLAIMED |
| T3 | Chart: if the wide code is one-to-one and the chart has a left inverse on its image, the chart's code is one-to-one at width \|C\|. | Proposition (chart), two-line proof. | FROZEN |
| T4 | The rebuild error bounds, per direction, what the chart leaves undetermined, on held-out subjects. It gives the width; it does not certify the chart at that width. | Lemma (rebuild bound); finding 7's limits. | FROZEN |

## Diagnosis on the synthetic bank (main bank: 7 factors, \|C\| = 7, matched width 8 units)

| # | Claim | Evidence | Status |
|---|---|---|---|
| C1 | At the matched width the recipe is complete in only about half of runs, and which seeds succeed is a lottery that the GPU type changes. | Non-linear: 6 of 10 (9 of 15 over all codes; stage 116). Linear: 3 of 5 (PC, stage 64) and 5 of 10 (A100, stage 76 B). Items 50, 51, 58, 61. | FROZEN |
| C2 | A failure costs the causal outputs. | Effect bias .115 / .113 for failures against .067 / .057 for complete codes (rbf learner; tabular covariates alone .60). Image–tabular discovery F1 .09–.11 lower (stage 95, 15 codes). | FROZEN |
| C3 | What a failing code loses, and to what: one factor's own direction (usually in the ventricle–burden plane), with that unit spent on a curve, a non-linear function of factors the code already holds. Wider codes put every extra unit into curves, never style. Standard collapse checks cannot see the failure. | Items 46, 56, 58, 63, 64. TwoNN of 16-unit codes 6.36 against the factors' 6.37. No style at any width (items 23, 63). Complete and failing codes have the same covariance spectra (stage 135). | FROZEN |
| C4 | No change to training makes the matched width reliable. | Code-batch variants, prediction weight, a compressed start, a harmonic penalty, temperature, projector heads, a sufficiency term, a frozen backbone (items 49–69). AnInfoNCE and a Euclidean loss 7 of 10 each, non-linear (stages 100, 111). Without code batches, plain InfoNCE and the Euclidean loss are 0 of 10 each (stages 110, 111). Longer training repaired one of two seeds; the other still fails at 20× the recipe, where its creep has stopped (stages 86, 86b, 93, 103). | FROZEN. One bank, 5–10 seeds per variant: say so |
| C5 | A failure detector at the matched width only (ρ1). | Failures read higher in 69 of 69 pairs at 8 units; 7 of 10 at 9–10 units. Training on ρ1 lowers it without fixing the code (items 59–61, 65, 67). | FROZEN as a minor tool, with its limits |

## Construction: identify wide, chart narrow

| # | Claim | Evidence | Status |
|---|---|---|---|
| M1 | Trained slightly wider (10 units, with code batches), the codes are complete. | 15 of 15 on the main bank (stage 116). Quarter bank: 8 of 10 at 10 units, 7 of 10 at 11. Fresh seeds replicate (stages 85, 97). | FROZEN |
| M2 | The chart at \|C\| of a complete wide code is complete. | Non-linear: 28 of 28 (main and quarter banks 18 of 18, stage 96; fresh seeds 10 of 10, stage 97). Linear: 14 of 28. At \|C\| + 1 the linear rule passes 25 of 27. Below \|C\| (6-unit charts): 0 of 4. | FROZEN |
| M3 | The conclusions do not depend on the .40 threshold. | Every conclusion stands from .35 to .45. Below .30 the kernel readout stops discriminating; at .50 codes that hold everywhere else begin to fail (stage 98, described). | DESCRIBED |
| M4 | Label-free pick: the code that best predicts the other runs' shared content is complete. | It scores higher in 10 of 10 pairs at 9–10 units and 68 of 69 at 8. The top of three is complete in 194 of 196 triples (finding 7). It needs a complete run among those compared. | FROZEN. LIMIT where failures miss narrowly (sections bank, stage 87, before the non-linear reading: 16 of 24 pairs, 62 of 100 triples against 48 by chance) |
| M5 | Label-free width: the smallest width whose chart rebuilds the wide code within .10 is \|C\|. | 9 of 9 complete 10-unit codes, 10 of 10 on fresh seeds; 8 on the sections bank, where the section is one dimension (9 of 10). Incomplete codes read one less. | FROZEN. The bound sets the width; it does not certify the chart (T4) |
| M6 | Downstream, keep the wide code for adjustment. Use the chart for completeness at \|C\| and for linear readability. | The charts' bias is .077 / .066 against .067 / .057 for complete 8-unit codes (8 of 9 keep their parent's estimates; stage 95). Fresh seeds: 7 of 10 keep them, +.01 on average (stage 97). Complete 16–32-unit codes .076–.083 / .069–.078; their 8-unit charts cost more the wider the parent (stage 99). | FROZEN |
| M7 | It holds when the factors are independent. | Every complete code and every 7- and 8-unit chart is complete (stage 102). | FROZEN |

## Baseline: reconstruction (autoencoder) codes on the synthetic bank

| # | Claim | Evidence | Status |
|---|---|---|---|
| B1 | At the same widths (8 and 10 units), reconstruction codes are never complete, carry style, and give worse causal outputs. | Complete 0 of 10 at both widths, against 6 and 10 of 10. Own-style excess .84 against .01–.02. Effect bias .19–.21 against .07–.09. Discovery F1 .59–.62 against .92–.95 (stage 123). | FROZEN |
| B2 | The causal gap is missing content, not style. | Given every true factor, the two objectives' biases match (.002–.005 against −.006 to .000). Burden explains .55–.59 of the gap; the rest comes from thickness, sulcal width (T1), and ventricle and temporal (FLAIR), which the autoencoder under-reads in all 20 codes (stage 135). | FROZEN |
| B3 | Width does not close the gap: at 16 units, twice the factor count, the reconstruction code is still never complete, never reads lesion burden, and keeps the causal gap. The cause is the objective, not the width. | Effect bias +.090 / +.111 over stage 99's 16-unit contrastive codes (rule W). Three own-part directions below .40 per code, against 0 (rule K). Burden's own part −.08 / −.03. Complete 0 of 5 against 5 of 5. Style .86 against .01. Discovery F1 .67 / .61 against .95 / .96. Every true factor added closes the gap (.002). Same covariance spectra (4.08 against 4.12; stage 136). | FROZEN |

## ADNI (no ground truth: FreeSurfer anchors)

| # | Claim | Evidence | Status |
|---|---|---|---|
| A1 | ADNI has no small shared width. The label-free width follows the trained width, then levels off at about 17. | 16 units read 9–10, 20 read 10–13, 24 read 14–17 (stage 90: rule 1 fails). Calibrated width 16.78 at 256 units and 17.01 at 512; the gain per doubling fell 3.1, 1.4, 1.1, 0.2 (stage 127). FreeSurfer anatomy needs 8–12 units (stage 105). | FROZEN as a description; the method is applied with the width as a chosen tolerance |
| A2 | The codes read FreeSurfer anatomy; so does the autoencoder. | Against the matched-width chart, the 64³ autoencoder is within .03 on ICV and ventricles. It falls short on brain (T1 −.07), hippocampus (T1 −.09) and WMH (FLAIR −.09), and not on thickness (stage 134). Both read the weak factors poorly: WMH (mostly FLAIR-only) and thickness, which the image itself reads at only .15–.19 at 3 mm and at 2 mm (stages 130, 131, 133). | FROZEN for the seven anchors |
| A3a | Across FreeSurfer's whole table, ADNI's trained codes read anatomy alike whatever the objective, with no deficit on small structures. | 254 measures, 192 readable. Both autoencoders are within .02 of the 14-unit chart in every family and view. Rule G is partly by the letter, but the smallest third's mean deficit is −.004, against the −.05 the rule needed. The replica of stage 134 is exact (stage 138). | FROZEN (G partly; the parity itself is described). It extends A2 and A4 to the whole table |
| A3b | A readout fitted on one scan's contrastive code works on the other scan's code with no adaptation. | Median ratio to within-view R² .90–1.07 for the picks and charts. The autoencoders (separate networks per scan) fail without a map and reach .78–.93 with a ridge map fitted on paired subjects (stage 138). | DESCRIBED (the rules fixed no test). It is alignment's practical consequence, close to true by construction |
| A3c | View symmetry: the contrastive code reads each structure equally from either scan, while the autoencoder follows its scan. | Rule S is unreadable, because the scans differ too little across structures (gap spread .055 against the 2 × .038 needed). Described slopes: contrastive −.03 to +.07 (intervals contain 0), autoencoders +.21 [.09, .43] and +.36 [.26, .49]. Post hoc: the contrastive codes read WM hypointensities at .24–.31 from either scan, near the T1 image's .33, against FLAIR's .54 (stage 138). | NOT CLAIMED as a test. The slopes may be shown as a description, labelled as such |
| A3d | With the table's main axes removed, ADNI's codes read each measure's own part alike whatever the objective. The synthetic own-part deficit does not transfer. | The top 5 components (41% of the variance) are removed; 38 own parts are readable, mostly subcortical volumes. Against the 14-unit chart: 64³ +.022 [+.001, +.043], 16³ +.030 [+.006, +.051]. Against every contrastive code at k = 0–20, within −.03 and +.05; every code reads 28–53% of the image's own-part R² (.164). Of stage 112's anchors' own parts, only the ventricle, brain and FLAIR's wmh are read, and no autoencoder − chart interval excludes 0. FLAIR's wmh own part (image .29, T1 image .01) is missed by the chart (.03) and the 64³ (.01) alike (stage 139). | FROZEN as parity (rule O partly, on the autoencoders' side). The contrastive code does not win on ADNI's own parts |
| A3e | Without labels, ADNI's contrastive codes hold reproducible content the autoencoder's code cannot predict; no label we have shows what it is. | Stage 141 (M: misses some): another 20-unit seed, cut to 14 components, predicts .76–.82 of each 20-unit code; the 64³ and 16³ autoencoders predict .62–.70. G +.140 [+.125, +.154] and +.103 [+.092, +.114]; the picks and charts +.055 to +.106, every interval above 0. The same test on the synthetic bank (P sees it) finds 7–15% there, 73–77% of it the factors' own parts. On ADNI, read jointly, the chart adds +.008 / −.001 on average over MMSE, the plasma markers, diagnosis and age (stage 142, J partly); hints only on diagnosis and MMSE (+.045 and +.042 to the 64³, intervals above 0). The whole FreeSurfer table and its own parts are at parity (A3a, A3d). | FROZEN for M (misses some) and J (partly). Stage 143: the content is diffuse (top three directions .39–.42, D partly) and unnamed (N: FreeSurfer reads the first direction at .14–.18; acquisition, scan statistics and geometry add ≤ .03 beyond anatomy), so it is not shared nuisance; its maps lie in tissue (deep white matter in T1). What it is remains OPEN: anatomy that regional volumes and thickness do not summarize is the leading reading, untested. The test cannot see a factor both codes miss |
| A4 | ADNI's confounding benchmark does not separate the objectives. | Every trained code removes about the same share (G .33–.37), and the image's PCA as much or more; B fails (2 of 10; stages 112b, 122). Wide codes' 32 directions .33–.38 (stage 132). The reason: no *measured* ADNI factor is kept by one objective and dropped by the other (stages 133, 134, 138, 139). Stage 141 shows the contrastive code does hold content the autoencoder lacks (A3e), so say "measured". | FROZEN as a negative result, explained |
| A5 | Reconstruction training puts the acquisition protocol into the code; contrastive training adds little to what an untrained network reads. | T1-protocol margin, T1 / FLAIR: the trained autoencoders .22 / .20 (64³) and .24 / .26 (16³), against their untrained networks' .01 / .03 and .09 / .08, so reconstruction training adds +.21 / +.17 and +.15 / +.18. The contrastive codes and charts read .03–.05, +.01 to +.05 over their twins (−.01 to .02) (stage 125, `causal/stage125/out/summary.txt`, with its 4 Dec correction). The protocol is shared by a session's two views, so this is not the theory's per-view style prediction: the theory says the code keeps shared nuisance. Per-view style on ADNI is unmeasured. Rules N and S were unresolved; whether the protocol matters causally is untested (stage 128 unreadable). | DESCRIBED. Never "drops" the protocol |
| A6 | Plasma-marker links (p-tau217, NfL beyond age and sex). | They hold for trained image codes, but the autoencoder matches them on every result (stages 120, 124). Read jointly, the chart adds nothing to the autoencoder on the plasma markers either (stage 142: p-tau217 +.015 / +.003, GFAP +.008 / −.008, NfL −.033 / −.013, Aβ42/40 negative). No plasma marker is adjacent to the image in any graph. | NOT CLAIMED as evidence for the method. Possible as an application, with the autoencoder's parity stated |

## Limits (stated in the paper)

- **L1. The method needs a complete wide code to start from.** There are none without code batches (0 of 5 at 10
  units, stage 116). There are none where the lesion's exact position is shared (drawn bank, 0 of 19 at 12–16 units,
  read non-linearly). Where only its section is shared (the quarter bank), 15 of 20 are complete at 10–11 units
  (linearly 9 of 20). Code batches are part of the method; present them as conditioned negatives.
- **L2. One synthetic generator.** Two banks share it, plus independent factors (stage 102). An outside replication
  (Multimodal3DIdent) is proposed but not designed.
- **L3. Region-crop views.** These work in simulation: S10–S13's crop and overlap arms are complete in 6 of 6
  in every arm. They were not testable on the bank's images: stage 137's geometry gate failed, because the lesion
  crop leaks brain size (R² .53) and the ventricle crop leaks brain (.16).
- **L4. ADNI has no factors,** so there is no completeness count on real data; only anchors (A1–A3).

## Not claimed

- The Gaussian spectral ranking account of failures (S1: every code complete).
- The linear hold rule as a headline (described only).
- The protocol-path confounding task (stage 128: its calibration failed, so it was a design failure).
- Training at 2 mm (stages 130–131): no gain on thickness or the hippocampus (rule T unresolved by the letter: FLAIR hippocampus −.05, every 2 mm seed below every 3 mm seed); WMH rises +.06 / +.08, described only; 4× the compute. Rule K keeps; the replica of stage 105 is exact. On own parts (stage 140) the 2 mm codes gain +.024 [+.011, +.037] (unresolved; every seed apart; the 2 mm image reads no more than the 3 mm one), and wmh's own part from T1 rises only to .05 (unresolved), so 2 mm does not make the lesion's own part shared; neither a 2 mm autoencoder nor 1 mm is proposed.
- Plasma-marker links as evidence for contrastive training (A6).
- That contrastive training keeps real anatomy's own parts better than reconstruction (A3d: parity on ADNI).

## Open before writing

1. Stages 136 (B3, read 7 Dec 01:50), 138 (A3a–c, read 6 Dec 23:45) and 139 (A3d, read 7 Dec about 08:00) are in. Stage 140 (2 mm own parts) is in ("Not claimed"). Stages 141 (A3e, read 7 Dec about 10:02) and 142 (A3e and A6) are in. Open from them: what ADNI's contrastive-only content is (a naming stage would read it against every label and scan-quality measure, and map where in the image it lives).
2. The outside replication (L2): design it with rules first, or state the single generator as a limit. This is the
   user's decision.
3. Standard metrics for the hold rule: an MCC/DCI table exists in `causal/metrics_mcc_dci/` (codex's, not yet
   recorded in HANDOFF). Read it before quoting it.
4. HANDOFF section 7 (next steps) is out of date and predates stages 99–138.
