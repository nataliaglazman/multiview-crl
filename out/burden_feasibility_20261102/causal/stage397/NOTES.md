# Stage 397: score the pairings

Rules: `RULES.md` (fixed 28 Dec 2026, 13:02 GMT, before any score). Claim and approval: `STAGES_CLAIMED.md`.

## How the rules were carried out (fixed before any real scan was read)
- **"Lying mainly in the region":** more than half of the structure's voxels, by stage 320's table (`homes.json`). For the right side the share was counted in the FLIPPED region (`region_measures.py`). 72 left and 66 right measures; right inferior parietal (.32) and right pars triangularis (.47) are not read. Structures without an entry in the table count as outside.
- **Removed from each size:** age, sex, head size and the other measures (205 to 234 of them), by plain least squares out of sample. Left out of the removing: the region's own measures, their opposite twins, and nine totals (all grey, cerebrum, each side's cortex, ...), which hold the region itself.
- **With so many predictors fitted on 710 people, the own parts carry extra noise,** so every score is lower than it could be, for all methods alike.
- **Flip:** 2 mm voxel i goes to 96 - i. The true midline lies half a voxel off, so the sides are 1 mm apart; the same for every method.
- **Reader:** every number scaled to the same spread, so no method gains from the size of its numbers; 15 penalties.
- **One ridge a pairing,** chosen at 32 numbers and kept at 16 and 64.
- **Two visits:** every pairing uses both visits' scans, so only the pairing differs.

## Checks before the job (`worlds.json`, `worlds.log`)
(a) A says yes in 10 of 10; (b) in 0 of 10; (c) highest score -.005. All pass. The whole job was rehearsed on a made-up ADNI folder (`fake_adni.py`), recount included.
The worlds are easy ones: in (a) the matching finds nearly everything or nothing.

## Result (job burden-s397-pairs, sent 28 Dec 2026 13:37 GMT, done 13:41; `back/result.json`, `back/stage397.log`)

**By the rules: THE TEST CAN'T ANSWER, for A and for B.** The whole base (512 numbers) reads the own parts at .004 on average; the rules ask for .05. The shared-pattern explanation is neither supported nor refuted.

| 32 numbers a scan | mean own-part R2 |
|---|---|
| compression | -.002 |
| matching T1 with FLAIR | -.001 |
| matching left with right | -.002 |
| rebuilding, same side / other side | -.002 / -.002 |
| whole base (512) | .004 |

- A (left-right minus T1-FLAIR): -.000 [-.004, +.003]. B (left-right minus compression): +.000 [-.002, +.003]. Recounted by a separate program: same. These small gaps are NOT a "no": nothing was read, so nothing could differ.
- No region's whole base is above .009; widths 16 and 64 are the same (.003 or less).
- **The pipeline does read anatomy:** whole hippocampal volume (after head size), left / right: compression .329 / .361, T1-FLAIR .355 / .383, left-right .397 / .401, whole base .390 / .436. One structure, no interval, no rule: not a finding. Its own part: .03 or less for every method.
- **Agreement of the 32 matched directions in new people:** T1-FLAIR .75 on average, left-right .46. Sizes agreeing more than the 32nd: 0% and 9%; since the readers found nothing, their directions are mostly noise and this says little.
- **Two visits** (264 training people): every pairing at -.003 to -.004.

**Why nothing was read, two reasons this job can't separate:** the strict own part (205 to 234 predictors taken out by plain least squares on 710 people) leaves mostly noise; or linear reading of raw 2 mm brightness doesn't hold what is left. Stages 368 and 393 use a milder own part (top five components out).

Deviations: none from the rules. The first try at 13:33 sent nothing (Run:ai login expired). The parts with per-person numbers are on the cluster only (`adni/stage397/parts`).
