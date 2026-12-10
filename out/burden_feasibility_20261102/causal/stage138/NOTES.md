# Stage 138: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 7883–8051 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 138: across FreeSurfer's whole table, does each ADNI code read anatomy equally from either scan, and does the autoencoder fall behind on small structures? (no training; rules written 6 Dec about 20:20, before its code ran and before any result; the user said "Yes let's do that" to writing the ceiling check's rules, then "I think we can do better on the ADNI stuff - can we run other comparisons to see this")

- **Why.**
  - Stages 105 and 134 read seven FreeSurfer anchors. Seven targets cannot show a pattern across structures, and
    the paper's ADNI section rests on two predictions that need one.
  - **The theorem's first step.** A contrastive code that carries only what both scans share is a function of either
    scan. So it should read each structure about equally well from its T1 code and its FLAIR code, whatever the two
    images show. A reconstruction code keeps what its own scan shows, so its view gap should follow the images'.
  - **The synthetic finding.** Reconstruction under-reads content that is shared but low in pixel variance (the
    lesion, thickness, sulcal width; stage 135). On real anatomy the counterpart is small structures. Stage 134
    hinted at it (hippocampus −.09 in T1), but seven anchors cannot test it.
  - UCSF's FreeSurfer 7 table (UCSFFSX7) has about 250 usable measures.
- **Targets.** The FreeSurfer 7 row that stage 105's table matched to each subject's T1 (`fs_imageuid` in
  `adni/stage105/anchors.csv`), read from UCSFFSX7 as stage 105 read it (FSVER 7, the latest run per image).
  - Families: subcortical volumes (`ST..SV`, aseg); cortical volumes (`ST..CV`, aparc, without ICV); cortical
    thickness (`ST..TA`) and area (`ST..SA`), 68 regions each. ICV (ST10CV) is its own target.
  - A measure enters if it is present and positive in at least 95% of the main training subjects whose family passed
    QC. This drops zero-inflated ones such as the vessels or the fifth ventricle. (Clarified about 20:35, while
    writing the code and before any result: counting QC failures as absent would have dropped every cortical
    measure, since about a quarter of the subjects fail a lobe's QC.)
  - QC: OVERALLQC Fail removes the subject. Any lobe's QC Fail (TEMPQC, FRONTQC, PARQC, INSULAQC, OCCQC) removes
    its cortical families; any of HIPPOQC, VENTQC, BGQC or CWMQC removes its subcortical family.
  - Volumes and areas enter as log(1 + x), thickness as measured, ICV as its log. Every other measure is
    residualized on log ICV by a line fitted on its training subjects: anatomy beyond head size, as in stage 105.
  - Subjects: stage 105's main subjects (the bank's kept subjects whose table row names the same two scans, with
    both views within 30 days) that have every measure of the family. Fitted on training subjects, scored on
    held-out ones (validation plus test).
- **Representations:** stage 134's set, unchanged.
  - Stage 112b's three picks (16 units s2, 20 units s42, 32 units s1), their method charts (11, 14 and 24 units)
    and their untrained twins.
  - The 64³ and 16³ autoencoders (14 units) and their untrained networks.
  - Each view's image as 64 PCA scores.
- **Readout:** stage 105's, unchanged (`adni_anchors.predict`, the pinned copy): kernel (`LooKernel`, which the
  rules read) and ridge (described). R² is read on the held-out subjects, with 1,000 paired-bootstrap resamples of
  them, shared by every representation.
- **Replica:** stage 105's seven anchors, through the same representations and readout, must match stage 134's
  kernel R² within .005.
- **Readable measures:** those the image reads at kernel R² ≥ .10 in at least one view.
- **Rule S, view symmetry.** For each representation r and readable measure m, the view gap is
  g_r(m) = R²(FLAIR) − R²(T1); the image's is g_img(m). b_r is the least-squares slope of g_r on g_img over
  readable measures, with an intercept.
  - **S can be read only if** the images' gaps spread beyond noise: the SD of g_img over readable measures must be
    at least twice the median bootstrap SD of one measure's g_img. Otherwise S is unreadable: the two scans differ
    too little across structures.
  - **S1, the contrastive codes** (the three picks and their three charts):
    - all six b ≤ .20: **the contrastive codes read anatomy equally from either scan**;
    - any b ≥ .50: **they do not**;
    - otherwise partly.
  - **S2, against reconstruction:** Δb = b(autoencoder) − b(the 14-unit chart, the autoencoders' width), with a
    95% bootstrap interval.
    - Both autoencoders Δb ≥ .20 with the interval above 0: **the autoencoders follow their scan and the
      contrastive chart does not.**
    - Both |Δb| ≤ .05: **no difference.**
    - Otherwise partly.
- **Rule G, small structures.** Over readable volumes (subcortical and cortical), d(m) = R²(autoencoder) −
  R²(14-unit chart), the mean of the two views. ρ is the Spearman correlation of d with the log of the volume's
  median over training subjects.
  - Both autoencoders ρ ≥ .30, and d's mean over the smallest third of the volumes ≤ −.05: **reconstruction falls
    behind on small structures**, the synthetic finding on real anatomy.
  - Both |ρ| ≤ .10: **no size effect.**
  - Otherwise partly.
- **Described:**
  - per representation and family, the median R² over readable measures (kernel and linear, each view);
  - the ceiling: the share of readable measures a code reads more than .05 above the weaker view's image;
  - cross-view transfer: a readout fitted on one view's training codes, applied to the other view's held-out codes.
    In (a) each view is standardized on its own training subjects; in (b) a ridge map from that view's code to the
    other's, fitted on training subjects, comes first. The median ratio of transferred to within-view R² over
    readable measures, both directions;
  - S and G for the other contrastive widths (11 and 24 units, and the picks); the measures with the largest
    deficits and gains; ρ's bootstrap interval.
- **Expectation** (written before any result; confidence low throughout):
  - About 230–260 measures enter, and 120–200 are readable at 3 mm (thickness and area regions often are not).
  - S can be read, narrowly. Most gaps are near 0; WMH, the choroid plexus and the ventricles favour FLAIR, cortical
    thickness T1.
  - S1 holds (b .0–.2). S2 partly: the autoencoders' b .2–.4.
  - G: partly, or no size effect. Stage 134 found parity on large anatomy and small deficits on the hippocampus.
  - Transfer: contrastive ratios .8–1.0 under (a). The autoencoders under .3 under (a), .6–.8 under (b).
- **Run:** one CPU-only Run:ai job (`burden-s138`, about 30–60 minutes), on stage 134's inputs plus UCSFFSX7.
  - **It needs the user's OK twice:** to copy UCSFFSX7 (`~/projects/siemens/data_adni/freesurfer.csv`, per-subject
    ADNI data) to the cluster's `adni/stage138/`, where it stays, and to submit.
  - Only `score.json` (R² per measure and representation, slopes, correlations, counts; no subject) and the log come
    back. The rules are read on the PC.
- **Ready 6 Dec about 20:26; not submitted.** Files in `causal/stage138/`:
  - `shared_measures.py` (bc51d9a6b49d): `score` on the cluster, `rules` on the PC. It uses the pinned
    `adni_anchors.py` (stage 134's copy, da8b2c4ebbc8) for the FreeSurfer reading, subjects, representations and
    readout.
  - `test_shared_measures.py` (b4a835930dd2): 6 tests pass on stand-in data.
    - QC, presence and adjustment.
    - Rules S and G on constructed cases: follows and falls behind, no difference, unreadable.
    - Transfer: shared codes transfer, and a ridge map rescues a rotated view.
    - An end-to-end run whose output holds nothing shaped like a subject ID, read by `rules`.
  - `job_s138.sh` (c7f04a67511c), `submit_s138.sh` (47865a18656a), `wait_s138.sh` (3095a7fb7724) and
    `measure_names.json` (f77dc4947c20; names from ADNI's data dictionary, nothing per subject).
  - `DRY=1 submit_s138.sh` passed every check up to runai, whose login on aicheadnode had expired:
    - every input is on the cluster;
    - `anchors.csv` is 9b483b2b54c1, `adni_width.py` 04369a9e05ec and `chart_check.py` 978d7496f9c3;
    - stage90's `panel_check.py` and `pool_check.py` are the PC's (92e7c6423f08, 2f8b736fe7ea);
    - no `adni/stage138` or `stage138/` exists yet.
  - Waiting for the user: a `runai login`, then the OK to copy UCSFFSX7 to the cluster and submit.
- **Submitted 6 Dec about 23:34, with the user's OK for both the copy and the job** ("Yes I've logged in do what you
  need to do", answering whether to copy the table and submit).
  - `submit_s138.sh` passed every check again, now including runai.
  - UCSFFSX7 is now at `adni/stage138/freesurfer.csv` on the cluster (c121d1fd11f4, the same checksum on both
    machines) and stays there.
  - `adni_anchors.py`, `shared_measures.py` and `job_s138.sh` were copied to the cluster's `stage138/`, each with
    its checksum checked.
  - The job is `burden-s138`. `wait_s138.sh` is watching (log `causal/stage138/wait.log`) and reads the rules into
    `causal/stage138/rules.txt` when the job is done.
- **Read 6 Dec about 23:45** (`causal/stage138/rules.txt`). The job ran 23:38–23:42. `score.json`, the job log and
  `score.log` came back, each checked for subject IDs (none).
  - **The replica is exact.** Stage 134's seven anchors match on 364 of 364 values within .005 (the largest
    difference is .0000).
  - **Measures:** 254 entered and 192 are readable: ICV 1 of 1, SV 45 of 48, CV 60 of 68, TA 24 of 68, SA 62 of 69.
    - The presence rule left out NonWMHypoIntensities and FifthVentricle.
    - Subjects (training + held out): 990 + 385 for ICV, 890 + 354 for SV, 740 + 279 for the cortical families.
  - **S: unreadable.** The images' view gaps spread .055 across readable measures, against a median bootstrap SD of
    .038, and the rule needs twice that (.077). The two scans differ too little across structures: apart from WM
    hypointensities (+.21 towards FLAIR), no gap exceeds .13.
    - Described: the slopes go the predicted way.
      - Contrastive picks −.03 to +.05 and charts .00 to +.07, every interval containing 0.
      - Autoencoders +.21 [.09, .43] (64³) and +.36 [.26, .49] (16³). Against the 14-unit chart: +.18 [.04, .41] and
        +.32 [.19, .47].
      - Had S been readable, S1 would hold and S2 would be partly (64³'s Δb is below .20).
    - Post hoc: noise in the images' gaps (reliability about .5) pulls every slope towards 0, so the autoencoders'
      slopes are if anything understated.
    - Post hoc, one measure: FLAIR's image reads WM hypointensities at .54, T1's at .33.
      - The contrastive codes read them at .24–.31 from either scan, near the T1 image: they keep what both scans
        show.
      - Neither autoencoder keeps FLAIR's extra either (64³ .28 / .20, 16³ .30 / .34).
  - **G: partly by the letter, but no deficit on small structures.**
    - ρ is +.24 [−.02, .34] (64³) and +.13 [−.10, .25] (16³), both below .30.
    - The smallest third's mean d is −.004 for both (the rule needed ≤ −.05). The rest is +.002 and −.007.
    - Against the other contrastive codes, ρ runs −.14 to +.35 and the smallest third's d −.021 to +.006.
    - The 64³ autoencoder against the chart:
      - largest deficits: right posterior cingulate −.09, fourth ventricle −.08, left hippocampus −.07;
      - largest gains: right cerebellum cortex +.10, left cerebellum cortex and right cerebellum WM +.08, CSF +.06.
    - Stage 134's hippocampus deficit is real but belongs to no size pattern.
  - **Described, family medians** (kernel R², T1 / FLAIR). Both autoencoders are within .02 of the 14-unit chart in
    every family and view. The 24-unit chart reads up to .03 more.
    - ICV: the codes .73–.75 / .70–.73, the image .75 / .71.
    - Subcortical: .27–.33 / .29–.33, the image .33 / .35.
    - Cortical volume: .12–.16 / .13–.18, the image .19 / .17.
    - Thickness: .11–.14 / .11–.13, the image .13 / .14.
    - Area: .12–.15 / .13–.16, the image .18 / .14.
    - Untrained networks read ICV (.31–.55) and little else (≤ .15).
  - **Described, transfer.** A readout fitted on one scan's contrastive code works on the other scan's held-out code
    with no adaptation.
    - The median ratio to within-view R² is .99–1.07 (T1 → FLAIR) and .90–.97 (FLAIR → T1). The charts give
      1.01–1.04 and .92–.95.
    - The autoencoders are separate networks per scan, so without a map they fail by construction (−.60 to −.16).
    - With a ridge map fitted on paired training subjects, the autoencoders reach .91–.93 and .78–.84. The
      contrastive codes reach 1.00–1.06 and .92–.98.
  - **Described, the ceiling.** The codes read more than .05 above the weaker view's image on .04–.12 of readable
    measures, contrastive and autoencoder alike. The 24-unit chart does so on .16 / .18, untrained networks on
    ≤ .01.
  - **Against the expectation:**
    - The counts are as expected.
    - S was expected to be readable, narrowly; it is not. The slopes are as expected: contrastive .0–.2, autoencoders
      .2–.4.
    - G came out partly, as expected, and in substance there is no size effect.
    - Transfer: the contrastive codes are a little higher than the expected .8–1.0. The autoencoders under (a) are
      below .3, as expected, and under (b) reach .78–.93 against the expected .6–.8.
  - **For the paper (`paper/CLAIMS.md` A3a–c).**
    - Across about 190 FreeSurfer measures, ADNI's trained codes read anatomy alike whatever the objective. Stage
      134's parity on seven anchors holds for the whole table, with no small-structure deficit.
    - View symmetry cannot be tested on ADNI with this design, because the scans differ too little across
      structures; its slopes are described only.
    - Alignment's practical consequence holds: one readout serves either scan.

