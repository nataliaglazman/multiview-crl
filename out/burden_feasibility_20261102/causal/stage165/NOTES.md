# Stage 165: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 11837–12011 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 165: why do ADNI's crops read their own anatomy weakly, and which change lifts it? (no training; rules written 8 Dec 18:40, before any of its code and before any result; the user said "no i want to continue the region work", then "Test the crop readout")

- **Why.** Every ADNI region step so far (stages 156, 158, 161) rests on how well each crop's features read the
  anatomy inside it, and on ADNI that reading is weak where synthetic crops read their own factors at .82–.95.
  Stage 156's step A, raw R² (kernel, cross-fitted, the lower scan), read before these rules as the baseline:
  MT → MTL .26, V → VENT .64, PV → WMH .41, LT → THICK .02, CX → THICK .04, DG → DGM .34. Candidate causes, each
  tested by changing one thing: too few features; misalignment (the scans are only rigidly registered, and the crops
  are population masks); and the labels themselves.
- **Own pairs (fixed):** MT–MTL, V–VENT, PV–WMH, LT–THICK, CX–THICK, DG–DGM (stage 156's groups and columns). CB
  against GLOBAL is described.
- **Readout:** stage 156's `read_crop` raw R² for the own group (kernel ridge, 5-fold cross-fitted, variance-weighted
  over the group's columns, the lower of the two scans), on the same subjects and the same FreeSurfer columns.
- **Arms** (each changes one thing from A0; features from the bank's scans, components fitted on its training split):
  - **A0** stage 156's features: the population crop, 64 components. Recomputed, and the job stops unless it
    matches stage 156's cached readouts within .02 on every own pair.
  - **A1, more features:** the population crop, 256 components.
  - **A2, position-free:** the population crop summarised by its intensity quantiles (5th to 95th percentile in steps
    of 5), mean and standard deviation, per scan.
  - **A3, tolerant crop:** the population crop dilated by 2 voxels (4 mm) inside the brain, 64 components.
  - **A4, the person's own crop:** each subject's own segmentation of the crop (the PC's per-subject Neuromorphometrics
    labels, `/data/natalia/ADNI_synthseg_segs_mni`, taken to the 2 mm grid as stage 156 built the population masks;
    PV built from the subject's own V), summarised as in A2. The mask's size is not a feature.
  - **Reference, not an arm (C):** the same segmentation's volumes of each group's structures (1 mm voxel counts;
    cortical volumes per lobe stand in for THICK; WMH has none) read against the FreeSurfer columns. It says how far
    a second segmentation of the same image agrees with FreeSurfer, so how high any image readout could go.
- **Rule R165.** For each arm, its gain on each own pair over A0.
  - An arm **lifts** the readout when its median gain over the six pairs is at least .10 and at least 4 of 6 pairs
    gain .05 or more. Of the arms that lift, the one with the largest median gain names the cause: A1 **too few
    features**; A2 or A3 **misalignment, fixed by position-tolerant crops**; A4 **misalignment that needs the person's
    own crop**.
  - **No arm lifts:** then C decides: median C at least .60: **the image carries the anatomy but no crop reading
    here gets it (unresolved)**; median C below .40: **the labels limit any image readout**; between: unresolved.
- **Described:** every arm's readout of every group in every crop (so the off-pair readings, such as CB against
  VENT, are seen); per crop, how well the population mask overlaps each subject's own (median Dice); the readout's
  link to that overlap across subjects (A0's out-of-fold error against Dice).
- **Synthetic control S165 (PC, first; must pass before any copying or submitting).** Stage 145's crops (V, L, T, C)
  on the 64³ bank, own pairs V–ventricle, L–burden, T–temporal, C–thickness. Every test subject's scans are moved by
  a random whole-voxel shift of up to 2 voxels on each axis (seed 165, the same shift for both scans), and the crop
  features are rebuilt. Passes if the shift lowers A0's median own readout by at least .10, A2 or A3 wins back at
  least half of that drop, and A4 (here, the crop moved with the subject's own shift) wins back at least .8 of it. If
  not, the arms cannot tell misalignment apart and nothing goes to the cluster.
  - *Amended 8 Dec 18:38, before any code ran:* A4 summarises the moved crop as A2 does, so its yardstick is A2 on
    the unshifted scans, not A0: A4 passes if it reads within .02 of unshifted A2. Shifts are drawn for every
    subject (training ones too, since the components are fitted there), up to 2 voxels per axis.
- **Synthetic part built 8 Dec 18:39** (`causal/stage165/crop_readout.py`, `test_crop_readout.py`: 6 tests pass;
  `crop_gate.py` pinned sha-identical to stage 156's). The synthetic control started 18:39 on the PC
  (`synthetic/s165.json`, `rules_synthetic.txt`). The ADNI part is not built.
- **Synthetic control read 8 Dec 18:42 (`causal/stage165/rules_synthetic.txt`). Rule S165: fails, so nothing is
  copied or submitted** (the user had said "yes, copy the segmentations and build the ADNI part and submit the job";
  the rules hold that until the control passes). Own readout, median of the four crops (V, L, T, C): A0 unshifted .90,
  shifted .71 (the shift costs .19: passes); A1 .62; A2 .57 (unshifted .71); A3 .73; A4 .71 (= unshifted A2: passes).
  - A2 and A3 win back .02 of the .19 drop, not half: position-free quantiles lose more than they save (L .25, T .39),
    and the 4 mm dilation helps V (.88) and L (.74) but costs C (.71). So the two "fixes" cannot show misalignment
    even where it is known to be there.
  - What it does show: a 2-voxel misalignment costs the crop components about .19 of R², and the person's own crop
    removes the misalignment completely (A4 = unshifted A2), but A4's quantile summary is weaker than components
    (unshifted .71 against .90), so A4 under-reads.
  - A design point found while building, before any ADNI data: on ADNI the person's own V crop is only ventricle, so
    its quantiles (mask size excluded) say little about ventricle size, unlike the population crop, whose CSF
    fraction tracks it. A4 against A2 is then not a pure alignment test there either.
- **Revision 1 of the rules, 8 Dec 18:46, written AFTER the S165 result above (so not blind to the synthetic
  numbers) and before any ADNI data; the user said "Yes, rewrite the rules".** What changes: A2, A3 and A4 leave the
  rule (S165 showed they cannot show misalignment); two moved-crop arms take their place. A0, A1, the readout, the own
  pairs, the reference C and the thresholds stay as written.
  - **M1, moved by the segmentation:** each crop keeps its population shape and size but is moved, per subject, by a
    whole-voxel offset that puts it on the person's own structure: the centroid of the person's own crop region (their
    Neuromorphometrics labels for the crop, 2 mm blocks at least half labelled) minus the mean of that centroid over
    the bank's training subjects, rounded, at most 4 voxels (8 mm) on each axis. PV moves with V. Then 64 components,
    fitted on the training subjects' moved crops. Only a position comes from the labels, never a size.
  - **M2, moved without labels:** the same, but the offset (up to 3 voxels on each axis) is the one at which the
    person's T1 best correlates with the training subjects' mean T1 over the crop dilated by 2 voxels. Both scans use
    the T1 offset.
  - **Rule R165 (revision 1).** An arm lifts the readout when its median gain over A0 on the six own pairs is at least
    .10 and at least 4 of 6 pairs gain .05 or more. Of the arms that lift, the largest median gain names the cause: A1
    **too few features**; M1 or M2 **misalignment, fixed by moving the crop onto the person's anatomy** (M2: without
    labels). No arm lifts: C decides as before (median at least .60: the image carries the anatomy but no crop reading
    here gets it, unresolved; below .40: the labels limit any image readout; between: unresolved). C's median is over
    the five own pairs that have a reference (THICK counts for LT and CX; WMH has none).
  - **Synthetic check S165r (PC, fresh run, before any copying or submitting).** The same shifted synthetic bank (seed
    165, up to 2 voxels). M1's synthetic analogue is the crop moved by the true shift (a check of the machinery): it
    must win back at least .8 of A0's drop, or nothing goes to the cluster. M2 estimates the shift from the scans as
    on ADNI (the template is the mean of the shifted training scans): it enters the ADNI rule only if it wins back at
    least half of A0's drop; otherwise it is described there. Limit: the synthetic shift moves the whole head, so it
    tests the method, not ADNI's per-structure misalignment.
  - **ADNI details fixed now:** subjects without a segmentation, or whose segmentation's labelled region overlaps
    their T1 brain at Dice below .80 (2 mm), keep offset 0 (counted). Described: each crop's offsets (median size),
    how far M1 and M2 agree, the segmentation-to-scan Dice, A0's out-of-fold error against offset size, and every
    arm's readout of every group in every crop.
  - **Expectation** (written after S165): M1 lifts MT, V and DG by about .05–.15 but not THICK; M2 less (confidence
    low). The user's earlier OK to copy the segmentations and submit holds once S165r passes.
- **Expectation** (before any result): misalignment is the main cause, A4 lifts most, and THICK stays low in every
  arm because cortex is about one voxel thick at 2 mm (confidence moderate). C is high (at least .70) for VENT and
  DGM and lower for MTL.
- **Run.** The synthetic control on the PC. The ADNI part on the cluster as one CPU Run:ai job (the bank, stage 156's
  cache, and the subjects' row order rebuilt by matching the cached `geometry` rows to the bank exactly, as stage 163
  plans). A4 and C need the segmentations on the cluster: copying `/data/natalia/ADNI_synthseg_segs_mni` (11 GB, the
  user's own data, from the PC to the user's cluster folder, where it stays) needs the user's OK, as does the job.
  Only aggregates come back after the subject-ID check.
- **S165r read 8 Dec 19:20** (`synthetic/s165r.json`, `rules_synthetic.txt`): **it passes, and M2 enters the ADNI
  rule.**
  - Median own readout, lower scan:
    - unshifted .90;
    - shifted A0 .71, a drop of .19;
    - A1 (256 components) .62;
    - M1 .90, winning back .19 (it needs .15);
    - M2 .89, winning back .18 (it needs .10).
  - M1 restores every crop to its unshifted value (V .93, L .82, T .89, C .91). M2 comes close (.90, .76, .90, .88),
    though it finds the exact shift in only 2–23% of subjects (median error 1–3 voxels summed over the axes). An
    offset near the true one is enough for 64 components.
  - The user's OK stands. The message they answered "Yes, rewrite the rules" said the copy and submission would
    follow a passing fresh check.
- **Build notes for the ADNI path** (8 Dec about 19:05, before any ADNI result):
  - The smoke run crashed in reference C: no fake segmentation overlapped its fake brain, so no subject was usable.
  - Fixed:
    - C is skipped when fewer than 15 kept subjects have a usable segmentation, and R165 then says unresolved. This
      is a crash guard; the cluster has about a thousand subjects.
    - M1's offsets stay 0 when no training centroid is usable. Before, a NaN could be cast to an integer.
  - The smoke run now fills each fake segmentation over its own fake brain (overlap 1.0), so M1's offsets are
    exercised.
  - Tests: 10 of 10 pass.
  - The submit script's copy check now compares file counts and summed file sizes. Directory sizes differ between
    the PC's disk and NFS.
- **Smoke run passed 8 Dec 19:20** (`smoke.log`, "SMOKE OK"): 15 of 16 fake subjects usable for C, non-zero M1
  offsets, all four arms read, the rule printed. The fake numbers mean nothing.
- **Submitted 8 Dec 19:24 as `burden-s165`** (CPU; pod `burden-s165-qzchb`, started 19:25), on the user's OK ("yes,
  copy the segmentations and build the ADNI part and submit the job", carried by "Yes, rewrite the rules" to
  revision 1).
  - The segmentations are on the cluster at `/nfs/home/nglazman/data/ADNI_synthseg_segs_mni`: 2,592 files,
    10,885,522,595 bytes, the same as the PC's. They are the user's own data in the user's own folder.
  - The first attempt (19:21, `submit_1.log`) copied them, but its size check compared `mawk`'s `1.08855e+10` with
    the cluster's exact count, and stopped before submitting. Both sides now print whole numbers; the rerun's
    `rsync` skipped the copied files.
  - The 23 code files match by checksum (`crop_readout.py` 2a684efb7e27, `job_s165.sh` c8dc09153b3d).
  - `wait_s165.sh` watches (`wait.log`). It copies back `readout.json` after the subject-ID check and writes
    `rules.txt`.
- **Read 8 Dec 20:05** (the job ran 19:25–20:01; `readout.json` passed the subject-ID check; `rules.txt`). **Rule R165
  (revision 1, M2 in): unresolved. No arm lifts the readout, and C's median, .44, falls between the lines.**
  - **Parity:** A0 reproduces stage 156's six own readouts exactly (MT .258, V .643, PV .413, LT .016, CX .044,
    DG .342), on 1,019 subjects.
  - **Own readout, lower scan (A0 / A1 / M1 / M2 / C):**
    - MT (MTL): .26 / .15 / .24 / .29 / .44;
    - V (VENT): .64 / .54 / .61 / .63 / .90;
    - PV (WMH): .41 / .32 / .38 / .48 / no reference;
    - LT (THICK): .02 / .03 / .02 / .03 / .21;
    - CX (THICK): .04 / .03 / .05 / .07 / .21;
    - DG (DGM): .34 / .27 / .33 / .38 / .70.
  - **Median gain over A0:**
    - A1 −.081: more components hurt in five of six pairs;
    - M1 −.014;
    - M2 +.031: PV +.07, MT +.04, DG +.04, below the .10 line.
  - **C, the segmentation's own label volumes read against FreeSurfer:** VENT .90, DGM .70, MTL .44, THICK .21. It
    uses 739 subjects, against A0's 1,019.
  - **Segmentations:**
    - 745 of the 1,019 kept subjects have one, and 692 of the 1,121 training subjects. The rest keep offset 0, as
      the rules fixed.
    - Overlap with the T1 brain: median Dice .887, 6 below .80.
    - M1's offsets have a median of about 1 voxel (31–53% zero, the missing segmentations included). M1 and M2
      agree on the offset for 5–20% of subjects and are about 1–1.7 voxels apart.
  - **Described:** A0's out-of-fold error barely tracks M1's offset size (Spearman −.02 to +.16; MT +.16, DG +.15).
  - **Reading (after the result):**
    - On ADNI, moving the crops onto each person's anatomy does not lift the readout. The synthetic control showed
      the machinery works when whole-voxel misalignment is there. So rigid misalignment of the crops is not what
      holds ADNI's readout down.
    - Where the segmentation's volumes read the measures well (VENT .90, DGM .70), the crops' components fall far
      short (.64, .34). The image carries that anatomy, and fixed-voxel components with a kernel readout do not get
      it out.
    - THICK's reference is a volume, not a thickness, so its .21 says little about the labels.
    - The open candidate is the readout itself. Stage 166's A166 (trained parcel blocks against the components)
      tests a learned readout, on geometric parcels.
  - **Expectation check:**
    - Before S165: misalignment was expected to be the main cause; it is not. THICK low in every arm, as expected.
      C high for VENT and DGM and lower for MTL, as expected.
    - Revision 1: M1 was expected to lift MT, V and DG by .05–.15; it lifts none. M2 was expected to do less than
      M1; it does slightly more.

