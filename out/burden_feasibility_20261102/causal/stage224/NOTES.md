# Stage 224: rules and readings

Claimed 15 Dec 19:27 for a split of the per-box codes. *Amended 15 Dec 22:35: the split was dropped after its noise check
(below: it restates stage 223's gap). With the user's OK ("Yes, co-register") stage 224 is the registration of each
subject's FLAIR to its own T1, the first step of the fix for stage 223's caveat.*

### Stage 224: register each subject's FLAIR to its own T1 and resample it onto the T1's grid (no training; on the PC; rules written 15 Dec 22:35, before the run)

- **Why.** Each stored scan was registered rigidly to the MNI T1 template on its own; the FLAIR was never registered to
  its own T1. Stage 223's caveat (`causal/stage223/align_check.txt`, 150 subjects) measured the FLAIR off its T1 by a
  median 1.36 mm at the deep grey (90th percentile 4.3 mm). Every T1–FLAIR comparison at fine scale mixes contrast with
  registration until this is fixed.
- **Inputs:** the files the bank reads, `/data/natalia/ADNI_stripped_masks/<subject>/{t1,t2}/` (one brain-stripped scan
  and one brain mask per view; 1,776 subjects have all four). The cluster's copy is the same data (15 Dec: 60 of 60
  sampled files byte-identical; 1,792 folders on both).
- **The fit** (`coreg224.py`; settings of `align_check.py`, whose controls passed): rigid (6 parameters), FLAIR moving,
  T1 fixed, Mattes mutual information (50 bins, 5% random samples inside the T1 brain mask), three resolutions
  (shrink 4, 2, 1; smoothing 2, 1, 0 mm), from identity. A second fit starts 4 mm off with another sampling seed.
- **The resampling:** the FLAIR and its mask, onto the T1's grid (the same 1 mm MNI grid). Brain values are averaged
  from brain voxels only (the resampled image divided by the resampled mask), so the brain's edge does not darken.
  The new mask is the resampled mask at .5 or more. Files keep their names and headers; only the voxel values change.
  The T1 is never touched.
- **Applied to a subject when all hold** (otherwise its original FLAIR is kept, linked unchanged, and the reason
  recorded):
  1. the fit raises the mutual information over identity (measured on every brain voxel);
  2. the two starts agree: mean displacement over the brain under 0.5 mm;
  3. plausible: largest displacement over the brain under 15 mm and every rotation under 5°;
  4. the written FLAIR, read back and fitted again from identity, is off by under 0.3 mm (mean over the brain).
- **Pass for the stage:** at least 98% of subjects applied; after correction, the residual at the deep grey has a
  median under 0.1 mm; the median T1–FLAIR brain-mask Dice rises.
- **Expectation:** about 1–2% flagged; the deep-grey offset before correction as in the 150-subject check (median about
  1.4 mm).
- **Outputs:** `/data/natalia/ADNI_flair_on_t1/<subject>/t2/` (the corrected FLAIR and mask under their original names,
  and `flair_to_t1.tfm`), `<subject>/t1/` linking the original T1 files, so the folder is a full data root for
  `adni_bank.py`. The per-subject table `qc.csv` stays beside them, outside the repo. Only aggregates come into the
  repo (`coreg_summary.json`).
- **Limits:** the FLAIR is interpolated a second time (linear, at 1 mm, before the bank's 2 mm block means). The T1's
  own registration to the template is unchanged, so both views now share the T1's placement, error included.
- **Next (each needs its own OK):** copy the corrected FLAIRs to the cluster; rebuild the bank's FLAIR half with the
  same subjects, rows and settings (the T1 half must come out byte-identical); re-read stage 223's FLAIR read; retrain
  the per-box codes.

## Noise check before the rules (15 Dec 19:40, `noise224.py 200`, output in `noise224.txt`)

One box at n = 1,019; two 32-unit codes of an 8-dim shared anatomy; target own part at R² about .06 from the code.
Each code is split, cross-fitted and label-free, into the part the other code predicts and the remainder. Rule as
drafted: the T1 remainder reads at least .02 more than the FLAIR remainder, with the paired interval above zero (one
seed).

| case | remainder gap | rule "above" | "below" | interval width | full-code gap |
|---|---|---|---|---|---|
| null (equal noise) | −.001 | .04 | .06 | .045 | −.001 |
| blurry FLAIR | +.036 | .69 | .00 | .053 | +.035 |
| T1-only variable in the target | +.015 | .29 | .01 | .046 | +.017 |

- **The remainder gap equals the full-code gap in every case** (within .002). The split's main comparison restates
  the gap between the two views' codes, which stage 223 already measured (DGM +.042 to +.048). The blurry and
  T1-only cases both give a positive remainder gap, as the session argued before the check.
- **So the split cannot separate the explanations,** and its rule would reproduce a known number. Rules not written;
  the user decides (15 Dec 19:40).

#### Stage 224 run (15 Dec 22:38–23:51, all 1,776 subjects; `coreg224.log`, `coreg_summary.json`; no subject IDs)

- **Self-test passed first:** identity reproduces the inputs (mask, affine and dtype exactly; values within 1e-6, interpolation
  round-off); a FLAIR moved by a known (2.5, −3.0, 1.5) mm and (2.0, −1.5, 1.0)° is corrected back within .026 mm.
- **Verdict as written: fails, on the share corrected.**
  - corrected: 1,659 of 1,776 (93.4%; needed 98%);
  - residual at the deep grey after correction: median .032 mm, 90th percentile .062 (needed a median under .1): passes;
  - T1–FLAIR mask Dice: median .965 to .972, 10th percentile .934 to .944 (needed to rise): passes.
- **The offset before correction, all 1,776** (as the 150-subject check): deep grey median 1.37 mm, 75th percentile 2.26,
  90th 4.07; 31% at least 2 mm (one bank voxel), 10% at least 4 mm. MTL 1.33, VENT 1.53, box 214 1.31, box 121 1.39,
  box 028 1.35, whole brain 1.60 (medians). No common direction (mean shift under 0.7 mm per axis); spread largest up–down
  (sd 2.0 mm).
- **The 117 held back** (the original FLAIR is linked unchanged for each):
  - **58 by the plausibility rule only:** the two starts agree (within .36 mm), the mutual-information gain is large (median
    .39, against .16 for the corrected), rotation median 6.5°, largest shift median 14 mm. 81% have mask Dice at least .9,
    so the bank keeps them.
  - **39 because the two starts disagree only:** the starts land a median 5.3 mm apart and the gain is small (median .037);
    51% have Dice at least .9.
  - **20 for both:** gain median .20, starts 4.7 mm apart; 55% at least .9.
- **Visual review** (FLAIR edges drawn on the T1 before and after, three per group and the two largest corrections applied;
  scratchpad only, not kept): the plausibility group's stored FLAIRs are visibly tilted off their T1, and the fit puts the
  edges back on the T1's ventricles and outline. The rule, written expecting 1–2% flags, was too strict: about 4% of the
  stored FLAIRs are off by 5–10°. In the disagreeing group, one example fitted well from identity (7°); others gain little
  and fit poorly from either start.
- **Nine starts for the 59 whose two starts disagreed** (diagnostic, 15–16 Dec, finished about 00:05; nothing written): starts landing
  on the best-MI fit (within 0.5 mm): 1 of 9 for 29 subjects, 2 for 5, 3 to 9 for 25. The 25 with at least 3 agreeing
  have a large best-fit gain (median .32), and their overlays look right. Most of the rest gain little: the two low-gain
  overlays viewed are broken FLAIRs (a fragment of brain where the skull strip collapsed), and 11 of the 12 with gain
  under .05 fall below the bank's mask-Dice cut of .9, so the bank already drops them.
- **What the bank keeps of the 117** (mask Dice at least .9): 78. Of these, 47 are the plausibility group (correct large
  corrections), 20 resolve with nine starts (at least 3 agreeing) and 11 do not.

#### Amendment A1 proposed (16 Dec 00:08, after the run and its review; post hoc, not applied; the user decides)

- Drop rule 3 (plausibility): the review shows the large corrections are right; the rule assumed the stored
  registrations were within 5° and 15 mm, and about 4% are not.
- For subjects whose two starts disagree: nine starts (identity, six 4 mm axis offsets, two 3° pitches); take the
  best-MI fit when at least 3 of the 9 land on it within 0.5 mm and it raises the mutual information. The rest keep
  their original FLAIR.
- Rules 1, 2 (for the others) and 4 (residual under 0.3 mm on the written FLAIR) stay.
- Expected: 1,742 of 1,776 corrected (98.1%); 34 held back, 11 of them kept by the bank's Dice cut.

#### Amendment A1 applied (16 Dec 08:27; the user: "Apply A1"; before any amended result)

- **Post hoc.** A1 was written after the run and its review, so the stage is reported both ways: as written it fails
  (93.4%); under A1 the share is read against the same 98%.
- **Who is refitted:** only the 117 held back. A1 drops a rule and adds starts only where the two starts disagreed, so
  the 1,659 already corrected are unchanged and not rerun.
- **How** (`coreg224_a1.py`, which imports the fit, resampling and checks from `coreg224.py`, unchanged):
  - starts agree (repeat under 0.5 mm): the identity-start fit, as before, without rule 3;
  - starts disagree: nine fits from identity, ±4 mm on each axis, and ±3° about the left–right axis (sampling seeds
    1–9; the 00:05 diagnostic's seeds were not kept, so its 25 may not reproduce exactly). The best-MI fit (every brain
    voxel) is taken when at least 3 of the 9, itself included, land within 0.5 mm of it (mean over the brain);
  - then rules 1 (mutual information raised over identity) and 4 (residual under 0.3 mm on the written FLAIR).
- **Outputs:** the as-run table is kept as `qc_asrun.csv` beside `qc.csv`, which takes the refitted rows; the as-run
  `coreg_summary.json` is kept, and A1's aggregates go to `coreg_summary_A1.json`.
- **Pass under A1:** the stage's three rules unchanged (98% corrected, deep-grey residual median under 0.1 mm, median
  mask Dice rises).

#### Stage 224 under A1 (run 16 Dec 08:29–08:47; `coreg224_a1.log`, `coreg_summary_A1.json`; no subject IDs)

- **Check first** (`coreg224_a1.py check`, three held-back subjects, one per reason group): the refit reproduces the
  as-run fits exactly (mutual information, repeat and displacement differ by 0). In the full run the repeat of all 117
  equals the as-run value (max difference 0 mm).
- **Verdict under A1: fails, by one subject, on the share corrected.**
  - corrected: 1,740 of 1,776 (97.97%; 98% needs 1,741);
  - residual at the deep grey after correction: median .032 mm, 90th percentile .064: passes;
  - T1–FLAIR mask Dice: median .965 to .973, 10th percentile .934 to .950: passes.
- **The 117 refitted:** 81 corrected.
  - Starts agreed (58, the plausibility group): 55 corrected. 3 fail rule 4, the residual on the written FLAIR
    (.31, .43, .85 mm against .3; rotations 5–7°). These were held back by rule 3 alone before, so rule 4 had never
    been run on them.
  - Starts disagreed (59): 26 corrected (at least 3 of 9 starts agree; the diagnostic found 25). Starts agreeing: 1
    for 29 subjects, 2 for 4, 3–9 for 26. The best-MI fit came from a non-identity start in 56 of 59.
  - Corrections applied under A1: rotation median 6.3° (largest 16.1°), largest displacement median 14 mm (largest
    30 mm). The five largest raise mask Dice from .89–.90 to .96–.98, with residuals .03–.08 mm.
- **Held back now: 36** (33 nine starts disagree, 3 residual), 13 of them with mask Dice at least .9, so the bank keeps
  13 subjects with their original, unaligned FLAIR (0.7% of 1,776). Expected 1,742 corrected and 34 held back: close,
  but the expectation did not foresee rule 4 failing for the large corrections.
- **What follows:** by the rules, both readings fail on the share. The other two rules pass and 98.0% of subjects are
  aligned. Using `/data/natalia/ADNI_flair_on_t1/` for the bank (dropping the 13 unaligned subjects, or keeping them
  with their original FLAIR) is the user's call, as is copying it to the cluster.
- **The user's decision (16 Dec about 08:50): "Use it, drop the 13".** The aligned root becomes the FLAIR source for
  the 2 mm bank, without the 13 still-unaligned subjects the bank would keep. Done as stage 227 (rebuild with the old
  bank's rows, and stage 223's FLAIR read redone). The held-back lists are `held_back_A1.txt` (36) and
  `held_back_A1_dice_ge_0.9.txt` (13) beside `qc.csv`, outside the repo.
