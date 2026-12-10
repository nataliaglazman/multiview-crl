# Stage 139: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 8052–8196 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 139: do ADNI's codes read the own parts of FreeSurfer's measures, and does the autoencoder fall behind there? (no training; rules written 7 Dec about 00:52, before its code ran and before any result; the user asked "What about reading the 'own parts' of each of the factors? Wouldn't that improve in the contrastive model", then said "Yep" to writing these rules and to submitting once they had seen them)

- **Why.**
  - Stage 138 read whole measures, adjusted only for head size. A few global directions dominate them: overall
    atrophy and ventricle size. Any trained 14-number code keeps those. In stage 138 the autoencoders are within .02
    of the 14-unit chart in every family, and their reconstructions keep size and ventricles.
  - On the synthetic bank the two objectives differ only in the own parts. The autoencoder under-reads each factor's
    specific part, and given every true factor the two match (stage 135).
  - On ADNI, own parts were tested only indirectly, as simulated confounding. Stage 122's rule B found 2 of 10, but
    226 subjects is noisy. This stage reads them directly, as the synthetic completeness rule does.
- **Subjects.** Stage 138's main subjects with every family passing QC and every entered measure present (the
  intersection of its family groups). Training is stage 105's training split; held-out is validation plus test.
- **Targets.**
  - **The table's own parts (rule O).**
    - The measures are stage 138's 253 entered measures other than ICV, transformed and residualized on log ICV
      exactly as stage 138 did, then each standardized on the training subjects.
    - The table's top k principal components are fitted on the training subjects. A measure's own part is its
      residual on them, Z(I − V_k V_kᵀ). Held-out subjects are projected with the training loadings.
    - **The rule reads k = 5.** k = 0 (whole measures), 1, 3, 10 and 20 are described.
  - **The anchors' own parts (described).** These are stage 112's own parts of the five adjusted anchors: brain,
    ventricle, hippocampus, thickness and wmh.
    - Each is the residual on icv, the other four and the covariates (age, sex, education, APOE4), by RBF kernel
      ridge cross-fitted in 5 folds over all of stage 112b's subjects (826).
    - They are computed with stage 112's `own_parts` (pinned copy, d63605f56b51) on stage 112b's covariate tables.
    - The readout is fitted on the training subjects' own parts and read on the held-out subjects'.
- **Representations:** stage 138's.
  - The three picks and their charts at 11, 14 and 24 units.
  - The picks' twins.
  - The 64³ and 16³ autoencoders and their untrained networks.
  - Each view's image as 64 PCA scores.
- **Readout:** stage 105's, unchanged (`adni_anchors.predict`, the pinned copy): kernel (read by the rules) and
  ridge (described). R² is read on the held-out subjects, with 1,000 paired-bootstrap resamples shared by every
  representation.
- **Readable own parts:** those the image reads at kernel R² ≥ .10 in at least one view.
- **Rule O, own parts against reconstruction (k = 5).** For each autoencoder and each readable own part m,
  d(m) = R²(autoencoder) − R²(14-unit chart), averaged over the two views. D is the mean of d over the readable own
  parts, with its 95% paired-bootstrap interval.
  - **O can be read only if** at least 20 own parts are readable. Otherwise it is unreadable: at 3 mm the image does
    not read the own parts.
  - Both D ≤ −.03, each interval below 0: **reconstruction falls behind on own parts** (the synthetic finding on real
    anatomy).
  - Both D ≥ +.03, each interval above 0: **reconstruction reads own parts better.**
  - Both |D| ≤ .01, each interval within ±.03: **no difference, even on own parts.**
  - Otherwise partly.
- **Replica.**
  - Stage 134's seven anchors within .005, as in stage 138.
  - Stage 112b's own share of each anchor on all subjects, within .005 of stage 122's `score.json`. (Stage 122
    reproduced stage 112b exactly; its values are brain .2988, ventricle .4849, hippocampus .5138, thickness .7456,
    wmh .6377.)
  - The FreeSurfer table is stage 138's cluster copy, checked by its checksum (c121d1fd11f4).
- **Described:**
  - D at every k, against every contrastive reference (the picks and the 11-, 14- and 24-unit charts), by kernel
    and by ridge;
  - D per family at k = 5;
  - the share of the table's variance the top k components take, and the median measure's own share;
  - training's gain on own parts: each pick's and chart's mean R² over readable own parts, against its twin's;
  - each code's mean own-part R² as a share of the image's;
  - the own parts with the largest deficits and gains;
  - the anchors' own parts per anchor and view, for every representation, with the autoencoders' d against the
    14-unit chart and its interval.
    - **Not blind for the hippocampus:** stage 134 already showed the 64³ autoencoder .09 below the chart on the
      whole measure in T1.
- **Expectation** (written before any result; confidence low):
  - 650–750 training and 240–280 held-out subjects. Stage 138's cortical group (740 + 279) bounds them.
  - The top 5 components take 35–50% of the table's variance.
  - At k = 5, 30–90 own parts are readable: mostly subcortical volumes, a few cortical volumes and areas, almost no
    thickness. So O is readable.
  - O is partly: D between −.03 and 0 for both autoencoders, the 16³ lower. Deficits in the hippocampus and
    amygdala, and gains in the cerebellum, as in stage 138.
  - The anchors' own parts: the hippocampus lower for the autoencoders in T1, wmh higher for the autoencoder in
    FLAIR, the ventricle level.
- **Run:** one CPU-only Run:ai job (`burden-s139`, about 15–30 minutes).
  - It reads stage 138's inputs (UCSFFSX7 stays in `adni/stage138/`) and stage 112b's `demographics.csv` and
    `apoe.csv`. Only code is copied to the cluster.
  - Only `score.json` (aggregates) and the logs come back, each checked for subject IDs.
  - The user said "Yep" to submitting once they had seen these rules.
- **Ready 7 Dec about 00:57. Submitted 7 Dec at 07:46 as `burden-s139`**, after the user said "Yes" to submitting.
  Every check passed, and the five copies match the PC's. Files in `causal/stage139/`:
  - `own_parts.py` (11daf0021267): `score` on the cluster, `rules` on the PC. It imports the pinned
    `adni_anchors.py` (da8b2c4ebbc8), stage 138's `shared_measures.py` (bc51d9a6b49d) for the measures, and stage
    112's `adni_confounding.py` (d63605f56b51) for the anchors' own parts, all copied in unchanged.
  - `test_own_parts.py` (2b1c64d247eb): 6 tests pass on stand-in data.
    - The residuals are orthogonal to the training components, and held-out subjects use the training loadings.
    - The table is built on the subjects every family shares, with stage 138's values.
    - Rule O's verdicts on constructed cases.
    - The anchors' own parts equal stage 112's `own_parts`, split back in order, and their replica reads.
    - End to end: an autoencoder holding only the global axes falls behind (D −.93), one holding what the chart
      holds shows no difference, and the output holds nothing shaped like a subject ID.
  - `job_s139.sh` (932ab254e99f), `submit_s139.sh` (03535f180e94) and `wait_s139.sh` (9d6b506271f2), all from stage
    138's.
  - `DRY=1 submit_s139.sh` passed every check, runai included.
    - Every input is on the cluster.
    - `freesurfer.csv` is stage 138's copy (c121d1fd11f4).
    - `anchors.csv`, `adni_width.py`, `chart_check.py` and stage90's `panel_check.py` and `pool_check.py` are as stage
      138 found them.
- **Read 7 Dec about 08:00.** The job ran 07:46–07:54 and was not preempted. `score.json` (ffd365e32646), `rules.txt`
  (e56f73430b3d) and `rules.json` (9cff1f5a98dd) are in `causal/stage139/`, with nothing shaped like a subject ID.
  - **Replicas pass.** Stage 134's seven anchors: 364 within .005, 0 differ. Stage 112b's own shares: 5 of 5 within
    .005.
  - **The table:** 253 measures on 710 training and 272 held-out subjects (ST68SV and ST8SV left out, present in 6%
    and 1%, as in stage 138). The top 5 components take .411 of the variance; the median measure's own share is .597.
  - **Readable own parts by k:** 189 (k = 0), 63 (1), 52 (3), 38 (5), 19 (10), 16 (20). At k = 5: 26 subcortical
    volumes, 5 cortical volumes, 3 thicknesses and 4 areas.
  - **Rule O: partly, on the autoencoders' side of zero.** D = R²(autoencoder) − R²(chart u14) over the 38 readable
    own parts at k = 5: ae64 +.022 [+.001, +.043], ae16 +.030 [+.006, +.051]. Both intervals are above 0, but ae64's
    point is below +.03, so it is not "better". Reconstruction does not fall behind on ADNI's own parts; against the
    14-unit chart it reads them slightly better.
  - **Described:**
    - Against every contrastive reference at k = 5 (kernel): ae64 −.001 (c16), +.012 (c20), −.015 (c32), +.005
      (u11), +.022 (u14), −.018 (u24); ae16 +.007, +.020, −.007, +.013, +.030, −.010. The autoencoders sit inside the
      contrastive codes' spread: below the 32-unit pick and its chart, above the 20-unit pick and its chart. Every k
      gives the same picture (all within −.03 and +.05). Ridge puts the autoencoders .00–.02 lower.
    - Per family at k = 5, against chart u14: ae64 SV +.040 [+.013, +.068], CV +.002, TA −.074 [−.116, −.027] (3 own
      parts), SA −.002; ae16 SV +.043 [+.011, +.071], CV +.001, TA −.023 [−.072, +.025], SA +.025.
    - Mean own-part R² as a share of the image's (.164): picks .42, .34, .50; charts .38, .28, .53; ae64 .41; ae16
      .46. Twins −.31, −.38, −.66; untrained autoencoders −.04 and .10.
    - Training's gain over the untrained network: picks +.119, +.118, +.190; ae64 +.074; ae16 +.060. The contrastive
      twins start lower, so this does not say contrastive training adds more.
    - Largest d at k = 5 (ae64 − chart u14): deficits FourthVentricle −.10, both superior parietal thicknesses −.08
      and −.07, LeftHemisphereWM area −.07, LeftSuperiorFrontal thickness −.07; gains the cerebellum +.17 (three
      measures), TotalGM +.16, ThirdVentricle +.11, cortical WM +.10 to +.11, Brainstem +.10. ae16 is alike
      (FourthVentricle −.10; cerebellum, TotalGM and brainstem +.11 to +.17).
    - The anchors' own parts (600 + 226 subjects), kernel R², T1 / FLAIR:
      - ventricle: image .41 / .40, chart .37 / .35, ae64 .35 / .38, ae16 .39 / .39;
      - brain: image .17 / .15, chart .07 / .07, ae64 .05 / .11, ae16 .10 / .11;
      - wmh: image .01 / .29, chart .00 / .03, ae64 −.01 / .01, ae16 −.03 / .15;
      - hippocampus and thickness: at most .05 everywhere, the image included.
      - Every autoencoder − chart interval contains 0. The largest difference is ae16's FLAIR wmh, +.112
        [−.001, +.217].
  - **Expectation:** subjects, the components' share, and the readable count and make-up right. O's verdict right
    but its sign wrong: I expected D between −.03 and 0 with the 16³ lower; both are above 0 and the 16³ is higher.
    Cerebellum gains right; hippocampus and amygdala deficits wrong (not among the largest). Anchors: the ventricle
    level, right; the hippocampus lower in T1, wrong (nothing is readable); wmh higher for the autoencoder in FLAIR,
    right for the 16³ (its interval just touches 0), wrong for the 64³.
  - **Reading.**
    - The synthetic finding does not transfer to FreeSurfer's measures. With the table's main axes removed, every
      14–32-unit code reads 28–53% of what the image reads of the own parts, and the autoencoders sit inside the
      contrastive codes' spread. Reconstruction does not lose ADNI's own parts, and the contrastive code does not
      gain them.
    - The one own part that behaves like the synthetic burden is wmh in FLAIR (the FLAIR image .29, the T1 image
      .01). The chart misses it (.03), and so does the 64³ autoencoder (.01). Only FLAIR sees it, so it is not shared
      content, and a code trained to agree across views is not expected to keep it. This matches stage 105's finding
      for the whole measure: the shared code keeps only the part of the lesion load that T1 also sees.
    - For the paper: parity on ADNI now holds for own parts as well as for whole measures (CLAIMS A3d).

