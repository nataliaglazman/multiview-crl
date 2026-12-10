# Stage 105: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 4250–4438 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 105: do ADNI's codes hold FreeSurfer anatomy, and does the method's chart keep it? (no training; rules written 1 Dec about 21:10, before any of its results; the user asked for it)

- **Why.** ADNI has no ground truth, and stage 90's label-free width follows the trained width. FreeSurfer's
  measurements are the real-data counterpart of the synthetic factors (anchors, finding 8). They test what the
  paper's ADNI section needs: that training put anatomy into the code, and that the method's chart keeps it.
- **Scans and matching** (`adni_anchors.py table`; PC-side sources only, no cluster data).
  - The bank's manifest has no scan dates or image IDs. The PC's LONI download trees do: `/data/natalia/ADNI` and
    `/data/natalia/ADNI_FLAIR/ADNI`, laid out as SUBJECT/DESCRIPTION/DATE_TIME/IMAGE_ID.
  - Each registered scan (`/data/natalia/ADNI_registered`) maps to its raw series by its description (dcm2niix
    collapsed repeated underscores), else to the subject's only date for that kind of scan. MUSE segmentations,
    masks and localizers are left out.
  - FreeSurfer: UCSFFSX7 (`~/projects/siemens/data_adni/freesurfer.csv`; FreeSurfer 7.2.0 and 7.4.1 only; the latest
    run per image). The row with the T1's image ID, else the subject's exam nearest the T1's date within 90 days.
  - Counts over the 1,795 registered subjects (data availability, not a result):
    - 1,792 T1s mapped;
    - FreeSurfer matched by image ID for 1,399 and by date for 315; 78 unmatched;
    - all seven anchors for 1,306. UCSF's QC left regions out in about 400 ADNI4 rows, mostly thickness and
      asymmetry;
    - all seven with both views within 30 days: 1,107.
  - **231 of 1,779 registered pairs have T1 and FLAIR more than a year apart** (different visits); 1,543 are the same
    day. Stage 90's codes were trained on such pairs too. Stage 106 (the other session) reads the same table.
  - On the cluster, `score --manifest` keeps a kept bank subject only if the table names the same two scans as the
    manifest (file names, `_brain_stripped` removed). The counts come back; the subjects do not.
- **Anchors** (UCSFFSX7 fields):
  - icv: ST10CV.
  - brain: total grey matter plus cortical white matter, ST154SV + ST152SV.
  - ventricle: log of lateral plus inferior lateral ventricles, ST37SV + ST96SV + ST30SV + ST89SV.
  - hippocampus: ST29SV + ST88SV.
  - thickness: mean cortical thickness, the 68 aparc regions' STxxTA weighted by area STxxSA.
  - wmh: log(1 + ST128SV), white-matter hypointensities.
  - asymmetry: left minus right cortical grey matter over their sum, ST147SV and ST148SV.
  - They stand for the synthetic factors brain, ventricle, temporal (hippocampus), thickness, burden (wmh) and lr
    (asymmetry). Sulcal has none.
  - A QC Fail blanks anchors: OVERALLQC all of them; VENTQC ventricle; HIPPOQC hippocampus; CWMQC brain and wmh; any
    lobe's QC thickness and asymmetry.
- **Targets.** icv as it is, and the other six residualized on icv by a line fitted on training subjects: anatomy
  beyond head size, the counterpart of own parts. The raw anchors are described.
- **Readouts.**
  - Each view's code (T1 / FLAIR) is fitted to each target on the training subjects that have it. R2 is read on the
    held-out subjects (validation plus test) that have it.
  - Linear: ridge, its penalty per target by leave-one-out. Kernel: `panel_check.LooKernel` (least squares, then RBF
    kernel ridge on the residual; its setting per target by leave-one-out). The rules read the kernel.
  - 95% intervals by paired bootstrap (1,000) over held-out subjects.
- **Subjects.** Main: both views within 30 days. Every subject with the anchor: described.
- **Representations.**
  - Stage 90's nine codes (16, 20 and 32 units; seeds 42, 1, 2; code batches; gauge recomputed).
  - Each one's untrained twin (`adni_anchors.py floor`): its architecture at its own init, TailCode's statistics and
    gauge filled from training images.
  - Every saved chart (2 to s − 1 units, all nine parents).
  - The image summary: each view's 64 PCA scores on the bank's stored basis (no network).
- **Picks** (stage 90): 16 units s2 (reads 10; the method's chart at 11), 20 units s42 (reads 13; chart at 14), 32
  units s1 (reads 23; chart at 24).
- **Rules.**
  - **H1, training put anatomy in the code.** For each pick and view, count the six adjusted anchors whose kernel R2
    is at least .10 above the pick's untrained twin.
    - Works if every count is at least 4 of 6.
    - Fails if any count is 2 or fewer.
    - Otherwise unresolved.
  - **H2, the method's chart keeps its parent's anatomy.** The 16- and 20-unit picks only: the parents inside the
    width rule's validated range (stage 90 C3's control). Compare each one's chart at k + 1 with its parent. Take the
    drop in kernel R2 (parent minus chart) on icv and the six adjusted anchors, in both views: 28 drops.
    - Works if every drop is at most .05.
    - Fails if any drop is above .10.
    - Otherwise unresolved.
    - The 32-unit pick's chart at 24 is described.
  - **Described:**
    - H3, the anchor width: the narrowest chart within .05 of its parent on icv and the six adjusted anchors in both
      views, beside the label-free reading, for all nine parents.
    - Every R2 with its interval, both readouts, raw and adjusted.
    - T1 against FLAIR, and each pass's three seeds against its pick.
    - The image summary.
    - Site (the PTID's first three digits) read from each code, its twin, the method's charts and the image summary:
      balanced accuracy by logistic regression over sites with at least 10 training subjects, against chance.
    - Every subject with anchors, pairs far apart included.
- **Expectation, written before any result** (confidence moderate for H1, moderately high for H2, low for every
  number):
  - **H1 works**, with 4–5 of 6 per view. Brain, ventricle, hippocampus, thickness and wmh beat the twin by .10 or more.
    Asymmetry does not: the code reads it under .15. The risk is a strong twin: random features already read size and
    the ventricles (twin icv .3–.6).
  - **H2 works.** The method's charts rebuild their parents' directions to within .025–.044 (stage 90), so the drops
    stay under .03.
  - **H3:** anchor widths of 4–9 for every parent, under every label-free reading (9–23). The 32-unit parents' are no
    wider than the 20-unit parents'.
  - **The picks' kernel R2, adjusted:** icv .6–.85; brain .3–.6; ventricle .6–.8; hippocampus .2–.5; thickness .2–.5;
    wmh .2–.5; asymmetry under .15.
  - **T1 against FLAIR:** within .10 on every anchor but wmh, which FLAIR reads better.
  - **Site:** well above chance in every code and in the twin.
- **Runs.** These wait for the user's OK, which covers copying the per-subject table to the cluster.
  - `causal/stage105/submit_s105.sh` rebuilds the table into a temporary folder and checks the cluster read-only. It
    copies `adni_anchors.py` and `job_s105.sh` to the checkout's untracked `stage105/`, and the table to
    `adni/stage105/anchors.csv`. It deletes the PC copy, then submits one A100 job, `burden-s105`.
  - The job: the nine twins (GPU, about 10 minutes), then scoring (CPU, about 30–60 minutes), then the read.
  - `wait_s105.sh` copies back only `score.json` (R2s, intervals, site accuracies, counts) and `s105.txt` into
    `causal/stage105/`.
  - **2 Dec: moved to the PC, with the user's OK (about 08:55).**
    - On the cluster, Run:ai's admission webhook refused `burden-s105` twice (07:39, 07:56).
    - The resubmission as `burden-s105b` (08:44) was accepted. Run:ai's control plane then left it and `burden-s105`
      stuck in Deleting; neither ever got a pod.
    - The user then OK'd copying the stage's per-subject inputs to the PC. `causal/stage105/run_pc_s105.sh` does it:
      - It copies them to `/data/natalia/stage105_pc/`, outside the repo, and checks every file's sha256 against the
        cluster's.
      - It rebuilds the table and checks it against the cluster's copy (`9b483b2b54c1`).
      - It runs the same three steps on the RTX 3090 and 16 CPUs.
    - Only `score.json` and `s105.txt` come into the repo. The copies are deleted after the read. The rules are
      unchanged.
    - **Changed about 09:00, before any result: the twins' calibration batches.**
      - The first PC run copied and checked all 232 input files and the table, then stopped in `calibrate`. ADNI's
        1,121 training subjects left a last batch of one, which a gauge in training mode cannot standardize. The
        cluster job would have stopped there too.
      - The batches are now 36 near-equal ones of 31–32, still over every training subject
        (`calibration_batches`, tested). No rule changes.
    - **Changed about 09:10, before any result: one-target groups.**
      - The second run exported all nine twins (about 3 minutes; all 1,552 bank subjects' scans are the table's),
        then stopped in scoring.
      - icv forms a group of its own, because every other anchor misses some of its subjects. RidgeCV returns a
        single target's predictions flat, so `r2` broadcast (385, 1) targets against (385,) predictions without an
        error. The bootstrap stopped it.
      - `predict` now keeps one column per target, and `r2` and `boot_r2` refuse mismatched shapes (tested). Nothing
        had been written: `score.json` is written only at the end. No rule changes.
- **Files.** `adni_anchors.py` (24 tests in `tests/test_adni_anchors.py`). A smoke run on the PC used synthetic data
  in ADNI's layout (the main bank, the factors standing in for anchors): floor export, charts, score with the image
  summary, and read all ran. It is a check of the code, not of ADNI: the trained code beat its twin on every factor,
  the 8-unit chart kept them (largest drop .02), the anchor width read 7 = |C|, and site read at chance (the labels
  were arbitrary).
- **Read 2 Dec 09:16** (`causal/stage105/s105.txt`, `score.json`; on the PC, 11 minutes of scoring). **H1 works. H2
  is unresolved, by .005 on one of 28 drops.**
  - **H1:** every pick and view has 5 or 6 of the six adjusted anchors at least .10 above its untrained twin. The
    counts are 5 and 5 at 16 units, 6 and 5 at 20, and 6 and 6 at 32 (T1, FLAIR).
    - Brain, ventricle, hippocampus and wmh clear the bar everywhere (margins .14–.80).
    - Thickness clears it too (.13–.36), but the codes read it only weakly (.09–.13); its margin leans on twins at
      or below zero.
    - Asymmetry's three passes (20 units T1; 32 units both views) are an artefact. The codes read it below zero
      (−.06 to −.03) and the twins further below (−.29 to −.19).
    - Counting asymmetry as a miss, every count is still 5 of 6, so the verdict does not rest on it.
  - **H2:** 27 of the 28 drops are at most .05.
    - The largest is .055, thickness in T1, from the 20-unit pick's chart at 14 (interval .00–.13; parent .09,
      chart .04).
    - The next is .048 (icv, FLAIR, the same chart).
    - Thickness is the anchor the codes read most weakly. By the letter H2 is unresolved; in substance the charts
      keep the anatomy.
    - The 32-unit pick's chart at 24 (described): drops −.05 to +.034, the largest again thickness.
  - **Described:**
    - **H3, the anchor width:**
      - from the 16-unit parents, 8–9 units (label-free readings 9–10);
      - from the 20-unit parents, 9–12 (readings 10–13);
      - from the 32-unit parents, 12–15 (readings 19–23).
      - So the reading sits 1–2 above what the anatomy needs at 16 and 20 units, and 7–8 above at 32, where stage
        99's control said it overshoots. The anchor width itself also grows with the parent's width.
    - **The picks (kernel, T1 and FLAIR):**
      - icv .54–.59, brain .46–.57, ventricle .76–.78, hippocampus .35–.42, thickness .09–.13, wmh .23–.29,
        asymmetry −.06 to −.01.
      - Linear readouts are within .05 of these. Each pass's three seeds are within .08 of one another.
    - **The image summary** (64 PCA scores per view, no network) reads as much (T1 / FLAIR):
      - icv .57 / .53, brain .52 / .54, ventricle .80 / .77, hippocampus .35 / .44;
      - thickness .10 / .13, wmh .31 / .55, asymmetry .12 / .05.
      - So 16–32 shared units hold about what 64 image components hold. The exceptions are FLAIR's wmh and
        asymmetry, which only the images carry.
    - **T1 against FLAIR:** within .10 on every anchor, wmh included (the codes read .23–.29 in both views). The
      FLAIR image reads wmh at .55, so the shared code keeps only the part of the lesion load that T1 also sees.
    - **Untrained twins:** icv .23–.39, brain .16–.33, every other anchor at most .21.
    - **Site** (balanced accuracy over 42 sites, chance .024):
      - codes .03–.09, twins .01–.05;
      - the method's charts .06–.07, the image summary .10–.11.
      - Weak, as stage 106 found, and above an untrained network.
    - **Every subject with anchors** (pairs a year or more apart included): within .06 of the same-visit numbers.
    - **Raw anchors** read high mostly through head size (brain .88–.92, ventricle .93–.95). That is why the rules
      use the adjusted ones.
  - **Expectation** (H1 works with 4–5 per view; H2 works with drops under .03; anchor widths 4–9, no wider at 32
    than at 20; icv .6–.85 and thickness .2–.5; FLAIR reads wmh better; site well above chance in code and twin):
    - H1 right, at 5–6 per view. The twin was weaker than feared (icv .23–.39 against .3–.6).
    - H2 wrong: two drops above .03, one above .05.
    - The anchor widths are wrong on both counts.
    - icv is slightly low and thickness well under its range; the other anchors are in range.
    - wmh is wrong for the codes and right for the image.
    - Site is wrong: weak in the codes and at chance in the twins.
  - **Reading.**
    - ADNI's shared codes hold FreeSurfer anatomy that training put there. Brain, ventricle and hippocampal volume
      and white-matter lesion load all read well above an untrained network. Cortical thickness reads only faintly,
      and asymmetry not at all.
    - The method's chart at k + 1 keeps that anatomy from the 16- and 20-unit parents: within .05 on 27 of 28
      drops, and .055 on the faintest anchor.
    - At 16–20 units the label-free width sits 1–2 units above the anatomy's width, so it does not throw anatomy
      away. Whether ADNI has a stable |C| stays open: the anchors' width also grows with the parent's.
    - The codes are compact rather than richer: 16 units hold about what 64 image components hold.
    - For the paper, this is the ADNI evidence that the narrow chart keeps the anatomy, with H2's .055 reported as
      it is.
  - **Files:** `causal/stage105/s105.txt`, `score.json` (aggregates only; no subject ID) and `logs/stage105_pc.log`.
    The per-subject copies in `/data/natalia/stage105_pc/` were deleted after the read.

