# Stage 130: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 7115–7201 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 130: does a 2 mm ADNI image carry FreeSurfer anatomy that the 3 mm image does not? (step 1: a 2 mm bank and a check; no training; rules written 4 Dec about 16:12, before its code ran and before any result; the user asked "can we also try to train the contrastive model at a higher resolution?", then chose to check first: "ok sure let's do that")

- **Why.** Every ADNI code so far reads a 3 mm bank (64³ block means of the 1 mm MNI grid). Cortical thickness
  (about 2.5 mm) is below that voxel size, and stage 105 found thickness read weakly and asymmetry not at all. Before
  training the recipe at 2 mm (step 2; about 20 A100 hours), this checks whether the 2 mm image itself carries more of
  that anatomy.
- **The bank:** `adni/bank_n4_96`, from the cluster's `adni_bank.py` (the one that built `bank_n4_64`).
  - The same data, labels, split check, N4 and exclusion rule as stage 68, with `--spacing 2 --res 96`: 2 mm block
    means in a 96³ box, the same 192 mm field.
  - Then `residual_bank.py` (t1, flair), which stores each view's 64-direction PCA basis and the normative residuals.
  - **Identity check:** every split must hold the 3 mm bank's subjects in the same order, or the job stops.
- **The check** (`resolution_check.py`): stage 105's targets and subjects, from `adni_anchors.groups_of`. The targets
  are icv and the six anchors adjusted for it, on the same-visit subjects. Fitted on training subjects, read on the
  held-out ones (validation and test).
  - **Whole image, linear (the rule's readout):** ridge on every voxel of the bank's population brain mask (voxels in
    the brain in at least half of 200 training subjects, as `adni_anchors.image_scores`). Solved in the dual, with the
    penalty per target chosen by 5-fold cross-validation on the training subjects.
  - **The 64 PCA scores (described):** stage 105's image summary with its own readouts (`adni_anchors.predict`:
    ridge and kernel).
  - **The paired difference,** 2 mm − 3 mm held-out R², with a 95% interval from 1,000 bootstrap draws of the
    held-out subjects (`adni_anchors.boot_indices`; the same subjects in both banks).
- **Rule R, the gate for step 2** (whole image, linear; held-out same-visit subjects):
  - **Gain:** for thickness or the hippocampus (adjusted), the difference is at least .05 with its interval above 0,
    in both views. **Step 2 is proposed.**
  - **No gain:** for both thickness and the hippocampus, the difference is under .02 in both views. **Step 2 is not
    proposed.**
  - Otherwise unresolved, and step 2 is the user's call.
- **Described only:** every target, including icv, brain and the ventricles (no change expected); the raw anchors;
  the 64 PCA scores' readouts; the bank's counts and timing.
- **Expectation** (confidence low):
  - Gain for thickness (.05–.15) in both views: at 3 mm a voxel holds more than the cortex's thickness, so partial
    volume blurs what 2 mm can separate.
  - Little change for the hippocampus (about .02–.05), icv, brain and the ventricles: coarse structures 3 mm already
    resolves.
  - The 64 PCA scores change little, because the largest directions are coarse anatomy at either resolution.
- **Run:** one CPU-only Run:ai job, `burden-s130-bank2mm` (32 cores): the bank (N4 dominates; `BANK_WORKERS=30`),
  then the residuals, the identity check and the check. Expected 1–3 hours. The bank (about 12 GB) stays on the
  cluster. Only `check.json` comes back, checked for subject IDs.
- **Step 2,** if proposed: stage 90 C's recipe on `bank_n4_96` (20 units, seeds 42, 1 and 2), with its own rules
  written before it is submitted.
- **Files** (`causal/stage130/`): `resolution_check.py`, `summary.py`, `job.sh`, `submit.sh`, `fetch.sh` and tests.
- **Ready, 4 Dec about 16:16; not submitted.**
  - Files: `resolution_check.py` 8aedc24114d1, `summary.py` c5068b157926, `job.sh` d3fff102e8c7, and
    `adni_anchors.py` pinned as committed (0965ed0, da8b2c4ebbc8).
  - `test_stage130.py` passes (4 tests) on toy banks.
    - The toy cortex carries a fine stripe mix whose angle is "thickness": two period-3 patterns of equal variance,
      each zero over every 3-voxel block. Block means of 3 ("3 mm") cancel it; block means of 2 ("2 mm") keep it.
    - The check reads that thickness at .96 at 2 mm and −.14 at 3 mm, reads an anchor with no image signal at about 0
      at both, and rule R says gain.
    - It refuses banks whose subjects differ.
    - The dual ridge equals scikit-learn's primal ridge at the same penalty.
  - **Two code details settled on the toy, before any ADNI data was read:**
    - The penalty grid (multiples of the training kernel's mean diagonal) runs from .01 to 10⁴. A wider low end let
      5-fold cross-validation pick a near-interpolating fit on the toy's 3 mm images (cross-validated R² .31, held-out
      −5.9). That would have faked a gain.
    - The toy's first version leaked "thickness" into the 3 mm images through each scan's SD; the stripes were made
      variance-neutral.
  - The bank's own log names excluded subjects, so it stays on the cluster. The job prints only its counts.
  - The user runs `submit.sh`.
- **Amended 4 Dec about 16:19, before submission (nothing ran):** the user's first `submit.sh` stopped at its
  read-only checks, because `panel_check.py` is not on the cluster (stage 105 ran on the PC).
  - Only the 64 PCA scores' kernel readout, described only, needs it.
  - `resolution_check.py` (now 6908971236db) falls back to `adni_anchors.predict`'s ridge half there.
  - `submit.sh` (54a551f829fc) no longer requires the file.
  - A fifth test checks that the fallback equals the ridge half exactly.
  - Rule R's readout is unchanged.
- **Submitted by the user, 4 Dec about 16:24** (`fetch.sh`'s first line). `fetch.sh` writes `out/summary.txt` when
  the job is done (it polls every 10 minutes, for up to 8 hours).
- **Read 4 Dec 17:04** (`causal/stage130/out/summary.txt`, `check.json`). The job ran 16:24–17:01: the bank took 34
  minutes, the residuals 1 and the check 1.5. **Rule R: no gain. Step 2 (training at 2 mm) is not proposed.**
  - **The bank:** `adni/bank_n4_96`, 96³ at 2 mm, 187,091 brain voxels against 55,019 at 3 mm. It holds the same
    1,121 / 275 / 156 subjects in the same order. The box cuts at most 1.8 mL of brain.
  - **Rule R (whole image, linear; held-out same-visit subjects; adjusted for icv):**
    - thickness: .15 → .16 (T1, +.004, interval −.006 to +.015) and .19 → .19 (FLAIR, −.000);
    - hippocampus: .45 → .45 (−.005) and .46 → .46 (−.000).
    - Every difference is under .02.
  - Described:
    - No anchor reads better at 2 mm in either readout. icv, brain and the ventricles are unchanged (raw ventricle
      .96 / .93 at both). wmh reads slightly worse at 2 mm (−.011 / −.017), and asymmetry is within noise.
    - The 64 PCA scores tell the same story (thickness .13–.15 at both).
    - The kernel half was not run, because the cluster has no `panel_check.py`.
  - **Expectation** (a thickness gain of .05–.15; little change elsewhere): wrong for thickness, right elsewhere.
  - **Reading.** Even a linear readout of every voxel reads cortical thickness only weakly (R² .15–.19), and 2 mm adds
    nothing: thickness is not resolved at either voxel size in these registered, block-averaged scans. Resolution is
    not what limits ADNI's codes on thickness, so a 2 mm model would not hold it better. The 2 mm bank stays on the
    cluster in case it is wanted later.

