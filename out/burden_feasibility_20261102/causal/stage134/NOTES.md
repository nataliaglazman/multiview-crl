# Stage 134: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 7456–7509 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 134: does the autoencoder keep ADNI's large anatomy as the contrastive codes do, and lose the weak factors? (no training; rules written 5 Dec about 15:13, before its code ran and before any result; the user said "ok let's do1" to scoring the autoencoders with stage 105's anatomy readout)

- **Why.** Stage 133's revised reading: the two objectives differ only on shared, low-variance factors. On ADNI both
  keep the large anatomy, and both miss the weak factors (white-matter lesions mostly FLAIR-only; thickness invisible
  at 3 mm). Stage 105 never scored an autoencoder, so the autoencoder's own anatomy is unmeasured.
- **Readout:** stage 105's `adni_anchors.py score`, the committed copy (da8b2c4ebbc8, as stages 112b–133 pin it),
  unchanged.
  - Held-out R² of icv and the six head-size-adjusted anchors (brain, ventricle, hippocampus, thickness, wmh,
    asymmetry), linear and kernel readout, same-visit and all subjects, with bootstrap intervals.
  - Scored: stage 120's 64³ autoencoder and the 16³ one (stage 115b follow-up), each with its untrained network;
    stage 112b's three picks (16, 20, 32 units) with stage 105's twins; the method's charts of those picks only (11,
    14, 24 units); the image's 64 PCA components.
- **Replica:** every representation stage 105 also scored must match its kernel R² within .005 (same-visit
  subjects). The comparison is within this run, so a failed replica is reported, not a gate.
- **The comparison:** the 64³ autoencoder against the matched-width 14-unit chart (the 20-unit pick's), kernel
  readout, same-visit subjects; Δ = autoencoder − chart, per anchor and view.
- **Rule L, large anatomy** (icv, brain, ventricle): **keeps it as well** if |Δ| ≤ .05 in both views for all three;
  **loses it** if Δ ≤ −.10 in either view for any; otherwise partly.
- **Rule W, white-matter lesions:** the mean of the two views' Δ. **Loses them** if ≤ −.05; **keeps them as well** if
  ≥ 0; otherwise unresolved. The stage 133 reading is **supported** if L keeps it as well and W loses them.
- **Described:** hippocampus, thickness and asymmetry; the 16³ autoencoder and both untrained networks; the three
  codes and charts; the linear readout; all subjects; site accuracy.
- **Expectation** (confidence moderate): L keeps it as well, W loses them (Δ about −.05 to −.15), hippocampus lower.
- **Run:** one CPU-only Run:ai job, `burden-s134`, about 5–10 minutes. Only `score.json` comes back.
- **Submitted 5 Dec 15:16** as `burden-s134`.
  - `test_rules134.py` passed: the pinned scorer ran on stage 122's toy subjects with an autoencoder-like code added,
    then the rules on its output.
  - `DRY=1 submit_s134.sh` passed every check. `job_s134.sh` c4cc4b0dc986; `adni_anchors.py` da8b2c4ebbc8.
- **Read 5 Dec 15:21** (`causal/stage134/rules.txt`, `score.json`; the job ran 15:16–15:20). **L: partly. W: unresolved.
  The stage 133 reading is not supported by the letter.**
  - **Replica:** 260 kernel R² within .005 of stage 105's (largest gap .0004); stage 112's twins are stage 105's.
  - **The 64³ autoencoder minus the 14-unit chart** (kernel, same-visit subjects, T1 / FLAIR): icv +.01 / +.03, brain
    −.07 / +.03, ventricle +.02 / +.03, wmh +.02 / −.09, hippocampus −.09 / −.03, thickness +.07 / +.02, asymmetry
    −.10 / −.07.
  - **Kernel R² (T1 / FLAIR):**
    - autoencoders: 64³ icv .57 / .53, ventricle .79 / .78, wmh .27 / .20, hippocampus .29 / .38; 16³ wmh .29 / .33.
    - contrastive codes: icv .55–.59, ventricle .76–.79, wmh .23–.29, hippocampus .35–.42.
    - the image's PCA components: wmh .31 / .55, hippocampus .35 / .44.
    - untrained networks: the autoencoder's ventricle .27 / .18, against the contrastive twins' .04 / .08 to −.02 / .21.
  - **Expectation** (L keeps it as well, W loses them): both wrong. L is partly, through brain in T1. W is unresolved:
    a deficit in FLAIR only, while the 16³ autoencoder reads WMH better than the chart.
  - **Reading.**
    - On ADNI the autoencoder holds the anatomy the contrastive codes hold, large and small: no factor is dropped by
      one and kept by the other. That makes stage 122's and 132's causal parity expected.
    - The synthetic gap comes from one factor, lesion burden: shared by both views, a few voxels, fully weighted by
      the tasks. The autoencoder drops it completely; the contrastive code keeps it (about .6). **Corrected by stage
      135:** the lesion is about a third to three-fifths of the bias gap. Every autoencoder code also under-reads
      thickness, and sulcal width (T1) or ventricle (FLAIR).
    - ADNI has no factor of that kind that either objective keeps. Lesion load is mostly FLAIR-only: every code reads
      .20–.33 against the FLAIR image's .55.
    - Stage 133's claim that the autoencoder loses ADNI's weak factors is withdrawn.
    - Whether view-sharing is the missing condition is untested: a synthetic bank with a FLAIR-only lesion would show
      it (GPU training; proposed, not run).

