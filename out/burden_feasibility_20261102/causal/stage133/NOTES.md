# Stage 133: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 7350–7455 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 133: why does the synthetic autoencoder's causal disadvantage not transfer to ADNI? (no training; rules written 5 Dec about 10:49, before its code ran and before any result; the user asked "Can you think of why the synthetic contrastive model is better than the autoencoder in causal tasks but this doesn't transfer to ADNI?", then "Run some tests if you need")

- **The explanation under test.** Reconstruction and contrastive objectives keep different things only when large
  view-specific variation competes with the causes for a small code.
  - On the synthetic bank, stage 123's autoencoder codes read their own view's gain at R² .75–.87 and bias at .45–.61
    (noise .05–.10), and every one misses a factor.
  - Gain and bias are a per-scan intensity scale and offset. ADNI's scans are z-scored inside the brain, which
    removes both by construction, so on ADNI the autoencoder has little view-specific variation to spend units on.
  - Separately, stage 112b's benchmark might not see a code that misses a factor at all.
- **Part A (PC, synthetic bank `bank_causal_nofield_fixedpos`, its 1,000 test subjects; stage 123's cached style
  targets):**
  - A1, does per-scan z-scoring remove the style? Each view's image summarized by 20 intensity quantiles inside the
    brain (non-zero voxels) plus its first 32 principal components (fitted on 1,000 training subjects). Then the R²
    (5-fold ridge) of the view's gain, bias and noise, from the raw images and from the same images z-scored inside
    the brain.
  - A2, how view-specific are the codes? For each of stage 123's 40 codes (20 autoencoder, 20 contrastive, 8 and 10
    units), the cross-view R²: one view's code predicted from the other's (5-fold kernel ridge, standardized units,
    averaged over units and both directions). Also the images' 32 principal components.
- **Part B (one CPU-only Run:ai job, ADNI, held-out subjects, fitted on training subjects):**
  - B1, the same cross-view R² for stage 120's autoencoder and its untrained network, stage 112b's three codes (16,
    20, 32 units) and their charts, and the image's 64 PCA components.
  - B2, a positive control for stage 112b's benchmark, unchanged (the wrapper and pinned copies as stage 132), task G,
    all subjects, rbf:
    - the anchors with one column left out, for each column;
    - the 20-unit code (each view) with its linear ventricle direction projected out, and with all six anchors'
      linear directions projected out (each fitted by ridge on the same rows).
- **Rule Z (A1):** z-scoring **removes the style** if gain's and bias's R² are at least .50 from the raw images and at
  most .10 from the z-scored ones, in both views. **It does not** if either stays at .30 or more. Otherwise partly.
- **Rule V (A2 against B1, kernel ridge):** take the median cross-view R² of the trained autoencoder codes.
  **ADNI's autoencoder is mostly shared** if ADNI's is at least .70 and exceeds the synthetic bank's by .20 or more.
  **The same** if they are within .10. Otherwise unresolved.
- **Rule P (B2):** the share removed by the 20-unit code minus that with its ventricle direction removed, median over
  views. **The benchmark sees a missing factor** if the drop is at least .10 (about the synthetic gap in effect bias);
  **blind** if at most .05; otherwise partly.
- **Described:** noise's R² under A1; the contrastive codes' and untrained networks' cross-view R² on both datasets;
  the linear version; every leave-one-anchor-out share; the all-anchors projection.
- **Expectation** (confidence moderate for Z, low for V and P): Z removes (noise stays). V: ADNI's autoencoder about
  .7–.9, the synthetic bank's about .3–.5, so mostly shared. P: sees (a drop of .10–.20).
- **Proposed, not run** (it needs GPU training and the user's OK): retrain stage 123's arms on a z-scored synthetic
  bank. If the explanation holds, the autoencoder's disadvantage there shrinks.
- **Ready 5 Dec about 11:05.**
  - `test_why_transfer.py` passes (4 tests): cross-view R² separates shared from view-specific toy codes; z-scoring
    removes toy gain and bias but not noise; projecting out removes linear predictability; the control's sets enter
    stage 112b's benchmark.
  - Part A runs on the PC (started 10:55).
  - Part B's `DRY=1 submit_s133.sh` passed every check. The real submission was blocked by the permission
    classifier, so nothing was copied or submitted; it waits for the user.
  - **Part B submitted by the user, 5 Dec about 14:59** (`submit_s133.sh`). `wait_s133.sh` copies `s133_adni.json`,
    `score.json` and the log back.
- **Part A read 5 Dec 10:58** (`causal/stage133/s133_synthetic.json`, `synthetic.log`; about 3 minutes on the PC).
  **Rule Z: does not.** Z-scoring removes gain but not bias or noise.
  - **A1** (R² of gain / bias / noise from 20 in-brain quantiles and 32 principal components, 5-fold ridge):
    - raw T1 .997 / .985 / .983, FLAIR .993 / .981 / .757;
    - z-scored T1 .11 / .78 / .80, FLAIR .07 / .57 / .66.
    - Why bias survives: the renderer (`eval/synthetic/synthetic_dataset.py`, `render_modality`) applies gain and
      bias before Rician magnitude noise and a smoothing. Near zero intensity (CSF at base .1, the background) the
      magnitude folds the noise, so the offset changes the shape of the intensity distribution, which no per-scan
      affine map undoes.
  - **A2** (cross-view R², kernel | linear, median over 10 codes):
    - autoencoder .69 | .67 at 8 units, .71 | .68 at 10;
    - contrastive .98 | .98 and .98 | .97.
    - The images' 32 principal components: .59 | .50 raw, .94 | .79 z-scored.
  - **Expectation:** Z wrong (expected removes, with noise staying; bias stays too).
  - **Reading so far.**
    - The synthetic autoencoder's codes are about 30% view-specific; the contrastive codes about 2%.
    - Z-scoring removes the synthetic style's largest part (gain, which the autoencoder read at .75–.87). It makes
      the images' main variance mostly shared (.59 → .94), but leaves bias and noise readable.
    - So "ADNI's preprocessing removes the style" is too strong. What it removes is most of the view-specific
      variance, which is what a reconstruction objective weighs.
    - Whether ADNI looks like the z-scored synthetic bank needs part B (its images' and codes' cross-view R²).
- **Part B read 5 Dec 15:05** (`causal/stage133/rules.txt`, `s133_adni.json`, `score.json`; the job ran 14:59–15:01;
  1,121 training and 431 held-out subjects). **Rule V: the same. Rule P: the benchmark sees a missing factor.**
  - **B1, cross-view R²** (kernel | linear; fitted on training subjects, read on held-out ones):
    - stage 120's autoencoder .64 | .64, its untrained network .21 | .24;
    - the 16-, 20- and 32-unit codes .82 / .81 / .78, the method's charts .83 / .80 / .71, the twins .05–.06;
    - the image's 64 PCA components .42 | .40.
  - **Rule V:** ADNI's autoencoder (.64) is as view-specific as the synthetic bank's (.70); the gap is under .10.
    ADNI's images are less shared across views (.42) than even the raw synthetic images (.59), and ADNI's
    contrastive codes less (.81) than the synthetic ones (.98).
  - **Rule P** (task G, all subjects, rbf):
    - The 20-unit code removes .351 / .375; with its linear ventricle direction projected out .245 / .264
      (drop .108); with all six anchors' directions projected out .088 / .094, the twins' level.
    - Leaving one anchor out of the anchors (1.01): thickness .77, icv .87, brain .88, ventricle .88, wmh .85,
      hippocampus .90.
  - **Described, from stage 122's scores** (WMH task, all subjects): contrastive codes .10, charts .08, the 64³
    autoencoder .05 / .07, the 16³ one .06 / .15, twins .01, anchors .97.
    - Stage 123's synthetic autoencoders drop the same factor in all 20 codes: the ventricle–burden pair reads about
      −.02, the lesion burden being a few voxels that hardly move reconstruction error.
  - **Expectation:** V wrong (expected ADNI's autoencoder mostly shared); P right.
  - **Reading.**
    - ADNI's preprocessing does not leave the autoencoder short of view-specific variation: it is as view-specific
      as on the synthetic bank.
    - The benchmark is not blind: removing one factor from a code moves it by .11.
    - So the gap must come from which factors differ. On the synthetic bank the autoencoder drops lesion burden, a
      factor that is shared by both views, low in variance, and weighted fully by the causal tasks. The contrastive
      code keeps it (pair about .6).
    - On ADNI the factors both objectives keep are the large shared anatomy (head size, brain, ventricles), which
      carries most of the benchmark's visible confounding.
    - The weak factors are missed by both. WMH (the burden analogue) is largely FLAIR-specific (stage 105: the image
      reads it at .31 in T1, .55 in FLAIR), so a contrastive objective has little reason to keep it; the codes remove
      .10 of its confounding, the autoencoder .05–.07. Thickness carries the most unique confounding in G (.23) and is
      readable by no representation at 3 mm (stage 130).
    - No ADNI factor sits where the two objectives differ: shared and visible but low in variance.
    - Untested: the autoencoder's own anatomy readout (stage 105 never scored it), and a synthetic bank whose lesion
      shows in one view only (the prediction: the contrastive advantage vanishes).

