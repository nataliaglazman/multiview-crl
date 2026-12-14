# Stage 191: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 191: on ADNI, does a second segmentation of the same scans agree with FreeSurfer on each structure's region-specific part? (no training; one CPU job; rules written 12 Dec 09:42, before any of its code and before any result; the user said "But first run that check you described", taken as this agreement check before stage 190's 1 mm check, which waits)

- **Why.**
  - In stage 179, neither the trained GEO16 blocks nor the regions' voxel components read the region-specific parts
    (stage 156's unique parts) of the medial temporal lobe, cortical thickness, deep grey matter, white-matter lesions
    or asymmetry (at most .05 in every region).
  - Two plain explanations compete:
    - **noise:** after brain size and atrophy are removed, little is left in each FreeSurfer measure, and much of that
      is FreeSurfer's own error;
    - **resolution:** the images at 2 mm do not show it (stage 190 tests 1 mm).
  - If a second tool's measurement of the same structures does not reproduce FreeSurfer's region-specific part, that
    part is mostly tool-specific. Then no image code can be expected to read it, at any resolution.
  - Stage 165's reference C read FreeSurfer's raw measures from the second segmentation's volumes: VENT .90, DGM .70,
    MTL .44. It never looked at the region-specific parts.
- **The second segmentation:** stage 165's per-subject SynthSeg labels (Neuromorphometrics atlas) on the registered
  1 mm grid (`/nfs/home/nglazman/data/ADNI_synthseg_segs_mni` on the cluster). Stage 165's usability rule is kept: the
  file exists, its grid and affine match, and its labelled region overlaps the subject's 2 mm T1 brain at Dice ≥ .80.
  Stage 165's `to_bank` and `seg_summary` are copied unchanged.
- **Subjects:** stage 156's 1,019 subjects (rebuilt exactly, as in stages 179 and 190) that have a usable segmentation
  (stage 165: 739).
- **Matched columns** (fixed here; FreeSurfer column, then the Neuromorphometrics label):
  - **VENT** (the positive reference):
    - ST37SV left lateral ventricle = 52; ST96SV right lateral ventricle = 51;
    - ST30SV left inferior lateral ventricle = 50; ST89SV right inferior lateral ventricle = 49;
    - ST127SV third ventricle = 4; ST9SV fourth ventricle = 11 (from stage 165's "vent" list).
  - **MTL** (volumes only; the four entorhinal and parahippocampal thickness columns have no counterpart):
    - ST29SV left hippocampus = 48; ST88SV right = 47;
    - ST12SV left amygdala = 32; ST71SV right = 31;
    - ST24CV left entorhinal = 117; ST83CV right = 116;
    - ST44CV left parahippocampal = 171; ST103CV right = 170.
    - The two atlases draw the entorhinal and parahippocampal regions differently, so those four can agree less for
      that reason alone.
  - **DGM:**
    - ST61SV left thalamus = 60; ST120SV right = 59;
    - ST16SV left caudate = 37; ST75SV right = 36;
    - ST53SV left putamen = 58; ST112SV right = 57;
    - ST42SV left pallidum = 56; ST101SV right = 55.
  - **ASYM:** FreeSurfer's (left − right)/(left + right) of the hippocampus (ST29SV, ST88SV) and of the lateral
    ventricle (ST37SV, ST96SV). The same index is taken from labels 48/47 and 52/51.
  - **Not covered:** THICK (the segmentation gives no thickness), WMH (no lesion label) and GLOBAL.
- **The measure, per matched column.**
  - **FreeSurfer side:** stage 156's target column z (acquisition-residualized, standardized). Its region-specific
    part is z minus its cross-fitted kernel-ridge prediction from every other group's columns. This is stage 156's
    `unique_parts` (`crop_gate.residual`), computed on these subjects.
  - **Segmentation side:** the label's log 1 mm voxel count, or the asymmetry index. It is residualized on the same
    acquisition one-hots (stage 154's `residualized`) and standardized. Its region-specific part is the same: minus
    its cross-fitted prediction from the same FreeSurfer columns, with the same folds.
  - **Agreement:** r² between the two region-specific parts.
  - **A group's agreement:** the median over its matched columns.
- **Rule R191.**
  - **Control:** VENT's agreement must be at least .25, or the check cannot be read.
  - **Per group, for MTL, DGM and ASYM:**
    - at least .25: **real: a second tool measures the region-specific part, and the image codes miss it**;
    - below .10: **mostly tool-specific: a second tool does not reproduce it**;
    - between: **partly**.
- **What follows.**
  - If MTL, DGM and ASYM are all "mostly tool-specific", the region-specific parts the codes miss are mostly
    measurement noise. Then no voxel size can be expected to recover them for these groups. Stage 190 could still
    test lesions and thickness, which this check cannot cover.
  - If any is "real" or "partly", there is region-specific anatomy the codes miss, and stage 190's 1 mm check is worth
    running.
  - Either way the user decides about stage 190.
- **Described:**
  - every column's agreement on the region-specific part, and on the whole measure (acquisition-residualized);
  - the number of usable subjects and the median Dice.
- **Expectation** (before any result; confidence low):
  - VENT clearly passes its control.
  - DGM is partly or real.
  - MTL is partly: hippocampus and amygdala agree better than entorhinal and parahippocampal.
  - ASYM is partly.
- **Run and data.**
  - One CPU-only Run:ai job on the cluster (`burden-s191`, 8–16 cores, 32–64 GB). It reads the segmentations, the
    2 mm bank (for the Dice check only) and stage 156's work folder and label tables.
  - Per-subject data stays on the cluster. Only `score.json`, `rules.txt` and the log come back, each checked for
    subject IDs.
  - Files go under `causal/stage191/`.
- **Amended 12 Dec 09:43, before any code or result: ASYM leaves the rule.** Stage 156's region-specific part of a column is that column minus what every other group's columns predict. ASYM's two columns are (left − right)/(left + right) of the hippocampus and of the lateral ventricle. Both inputs are columns of MTL (ST29SV, ST88SV) and VENT (ST37SV, ST96SV), so the other groups predict ASYM almost exactly, and its region-specific part is near zero by construction, on either tool. R191 therefore reads **MTL and DGM**, with VENT as the control. ASYM's whole-measure agreement is described only.
- **Built 12 Dec 09:47, before any ADNI run or result.** Hashes: 6dc341b06fb6 score191.py; 9786c76d1f46 test_score191.py; b4ec0be2210d job_s191.sh; 017847264496 submit_s191.sh; e7908be1ba9d wait_s191.sh; 
  - `test_score191.py` passes (`test_score191.log`), on stand-ins with no ADNI data:
    - 110 fake subjects with SynthSeg-style label maps on the 1 mm MNI grid, and a 2 mm bank whose brain comes from
      them (Dice 1).
    - By construction, VENT and MTL share each structure's own variation between the tools, and DGM's FreeSurfer
      values carry their own. The scorer gives VENT .97 (control passes), MTL .98 ("real") and DGM .00 ("mostly
      tool-specific").
    - A second test checks the verdicts at their thresholds.
  - **Clarification of the 09:43 amendment** (from the stand-in, before any ADNI result). "Near zero by construction"
    overstates it. ASYM is an exact function of MTL and VENT columns, so what remains of it after the other groups
    are removed is the kernel fit's error, not anatomy of its own. In the stand-in that error is large (n = 110) and
    agrees between the tools (.21 and .33), because both indices come from near-identical volumes. That is why ASYM
    stays out of the rule; its numbers are described only.
- **Dry run 12 Dec 09:49.** Every check passed: 2,596 segmentation folders on the cluster; the 2 mm bank, stage 156's work files and `adni_bank.py` present; stage 156's modules and stage 179's `score179.py` equal to the PC's (region_adni.py as recorded). The last check failed: Run:ai's login token on aicheadnode has expired ("Authentication failed. the token has expired"). Nothing was copied or submitted. `submit_s191.sh` now prints that error instead of stopping silently (37aa55a3980f; `submit_s190.sh` likewise, cf8172880901). Waiting for the user to run `runai login` on aicheadnode.
- **Submitted 12 Dec 12:57**, after the user renewed the Run:ai login ("okay run"). Every check passed (2,596 segmentation folders). `score191.py` (6dc341b06fb6) and `job_s191.sh` (b4ec0be2210d) were copied with matching checksums. `burden-s191` is running on CPU; `wait_s191.sh` watches it and will copy back only `score.json`, `rules.txt` and the log, each checked for subject IDs.

#### Reading, 12 Dec 13:10 (the job ran 12:57–12:59; the rules above are unchanged)

- **Subjects:** 739 of stage 156's 1,019 have a usable segmentation (745 found; median Dice .887), as in stage 165. No matched label had a zero count.
- **R191:**
  - **Control passes:** VENT's median agreement on the region-specific part is .71 (whole measure .91).
  - **MTL: real (.32).** Hippocampus .71 and .74; amygdala .46 and .51. Entorhinal .12 and .10, parahippocampal .07 and .17: the two atlases draw these differently, as noted in the rules.
  - **DGM: real (.51).** Thalamus .48 and .45; caudate .60 and .54; putamen .61 and .60; pallidum .41 and .46.
- **Described:**
  - Whole-measure agreement: VENT .91, MTL .51, DGM .70 (stage 165's reference C read .90, .44 and .70).
  - ASYM: region-specific .00 (hippocampus) and .15 (lateral ventricles); whole measure .47 and .94.
- **Expectation:** VENT passes (met); DGM partly or real (met: real); MTL partly (not met: real, carried by the hippocampus and amygdala, with entorhinal and parahippocampal low as expected).
- **What it means.**
  - The region-specific parts that stage 179's codes miss in MTL and DGM are not FreeSurfer's own error. A second tool, run on the same T1 scans, reproduces them: the hippocampus at about .7, the deep grey nuclei at .4–.6.
  - So stage 179's blanks in these two groups are a miss by the 2 mm codes, of anatomy a second tool can measure.
  - Both tools segmented 1 mm images (FreeSurfer the native scans, SynthSeg the registered 1 mm grid). This fits the voxel-size explanation but does not test it; stage 190 does.
- **Limit:** both tools read the same T1 scans. Agreement shows the variation is in the scans, not that it is biology rather than a shared property of the images. For this question that is enough, since the codes read the same scans.
- **What follows (from the rules):** MTL and DGM are "real", so stage 190's 1 mm check is worth running. The user's "Check only, decide later" was already the OK to submit that CPU check; the user asked only that this check come first. Stage 190 was submitted at 13:10. Training 1 mm parcels still needs the user's decision.
