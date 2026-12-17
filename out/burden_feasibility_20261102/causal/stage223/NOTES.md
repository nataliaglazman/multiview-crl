# Stage 223: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 223: on ADNI, how much of the MTL and DGM own parts can a T1–FLAIR content code hold? The 256 boxes' FLAIR components against their T1 components, and the per-box codes against the FLAIR read (no training: one CPU job; rules written 15 Dec 18:00, before any of its code and before any result; the user asked "think of the right comparison for our setting", then said "Write the rules" to writing rules for the FLAIR read at stage 212's 256 boxes)

- **Why.**
  - FreeSurfer measures every target on the T1 scan.
  - The theorem the codes follow (Yao et al. 2024, Theorem 3.2) assumes each scan is an invertible, noise-free
    function of its latents. A code that meets it is the same function of the shared content (the anatomy both scans
    show) whichever scan it reads. So the code is a function of the FLAIR scan too, and for any target t measured on
    T1:
    - **only** (alignment alone, at any width): the code reads t no better than the FLAIR scan does;
    - **all** (at the matched width): the code reads t exactly as well as the FLAIR scan does, when the two scans' own
      nuisances are unrelated given the anatomy. Then E[t | FLAIR] = E[t | content]. The targets are already
      acquisition-residualized (stage 156).
  - The T1 components read the content plus T1's own part of the target: FreeSurfer's T1-driven error, and anatomy
    that FLAIR does not resolve. A content code is not meant to reach them.
  - Stages 213 to 218 used the boxes' T1 components as the bar (MTL .094, DGM .136). Stage 156's anatomical masks
    read, T1 / FLAIR: MTL .083 / .043, DGM .137 / .058, VENT .129 / .130.
    - If the boxes show the same, the T1 bar overstates what any T1–FLAIR code can hold by about .04 (MTL) and .08
      (DGM), and stage 213's deep-grey shortfall is what the theory predicts.
    - Stage 213 named this explanation after its result, untested. Stage 214's T1–T1 test could not decide it: its
      matching task was solved outright.
  - Stage 212 read only the boxes' T1. The FLAIR read at the same boxes does not exist.
- **Expectation, before any result:**
  - R223a: "the T1 bar overstates" for DGM (confidence moderate) and for MTL (confidence low: box 214 holds the
    temporal horn, which is CSF and clear on FLAIR).
  - R223b: the T1-view codes "above" the FLAIR read for both groups (confidence low), by about the codes' lead on VENT.
- **The read** (no training):
  - **Boxes:** stage 212's GEO256 (`adni/stage212/parcels212.npz`); stage 156's anatomical masks (MT, DG, V) for the
    checks.
  - **Components:** each box's FLAIR voxels from `adni/bank_n4_96` (`{split}_flair.npy`, the same grid as T1) go to
    stage 156's `pcs`: 64 components, fitted on the training split, applied to stage 156's 1,019 subjects. The T1
    voxels go the same way (stage 212's read, recomputed as a check).
  - **Readout:** stage 212's, exactly: stage 156's targets (VENT, MTL, DGM; raw measures and own parts), its
    cross-fitted kernel ridge (`fast_reads`), and the box chosen on training folds among the 256 (`chosen`).
  - **The codes:** the per-box T1–FLAIR codes of seeds 42, 1 and 2, both views, at 160,000 steps (stage 218's exports),
    read the same way. If either of stage 218's verdicts reads "longer training lowers it", the 80,000-step codes
    (stage 216's) are used instead. This is stage 221's choice, fixed before stage 218's result (its scoring was still
    running when these rules were written).
- **Checks (the job stops if any fails):**
  - stage 156's subjects and targets rebuild exactly;
  - the masks' reads recompute stage 156's within .005: T1 MT–MTL .0832 and DG–DGM .1372; FLAIR MT–MTL and DG–DGM
    (.043 and .058 in stage 156's `score.json`);
  - the boxes' T1 reads reproduce stage 212's GEO256 reads within .002;
  - the FLAIR components' chosen read of VENT's raw measures is at least .30;
  - the code exports hold every bank subject and are finite; the T1-view codes' chosen reads reproduce stage 218's
    (or 216's) `score.json` within .002.
- **Noise, before the rules** (this session, 15 Dec 17:55; `noise223.py`): two out-of-fold predictors of one target
  at n = 1,019, 1,000 subject resamples, 400 simulated sets per case.
  - **No difference** (both R² .06 or .10, their errors correlated .3 to .9): the rule's ".02 with the interval clear of
    zero" fires 0–4% of the time.
  - **A mask-sized gap:** it fires 62–100% of the time for MTL (.094 against .054) and 98–100% for DGM (.136 against
    .058).
  - **Half those gaps:** 20–56% (MTL) and 46–99% (DGM). The more the two reads' errors agree, the higher.
  - **Choosing a box on training folds:** stage 212's shuffled-subject null read −.016 to −.003.
- **Plain explanations, named before any result.**
  - **If FLAIR reads less:**
    1. FreeSurfer measures on T1, so T1 holds its own errors. This is the quantity the stage measures, not a confound.
    2. FLAIR is coarser and noisier, and its acquisition differs across ADNI's phases.
    3. FLAIR is registered to T1, so a fixed box can hold slightly different tissue.
    4. 64 components and a kernel ridge read less than a better reader would.
    - (2) and (3) also limit what a T1–FLAIR code can share, so they do not change the bar. This stage does not
      separate them.
  - **If the codes read more than FLAIR:** a code may read more efficiently than 64 components (VENT measures this,
    where the masks' two bars agree), or the T1-view code keeps part of T1's own part.
- **Rule R223a** (is the T1 bar the content bar? MTL and DGM own parts): the boxes' T1 read minus their FLAIR read,
  each chosen on training folds; paired on the same subjects; 95% interval from 1,000 subject resamples (seed 223).
  - **"The T1 bar overstates the content bar":** at least .02, with the interval above zero.
  - **"FLAIR reads more":** at least .02 less, with the interval below zero.
  - Otherwise **"no different"**.
- **Rule R223b** (where do the codes sit against the content bar? MTL and DGM own parts): each seed's T1-view code
  minus the boxes' FLAIR read; paired; intervals as in R223a.
  - A seed is **above** with at least .02 more and the interval above zero, **below** with at least .02 less and the
    interval below zero, and otherwise **level**.
  - Per group: the category of 2 or 3 seeds; otherwise **"mixed"**.
- **Described:**
  - VENT in both rules. The masks show no T1–FLAIR gap for VENT, so the codes' lead there measures their reader's
    advantage over 64 components.
  - The FLAIR-view codes and the mean of both views' codes against the FLAIR read. Also each seed's T1-view minus
    FLAIR-view code (the theory says zero).
  - Every representation at the anchor boxes 214, 121 and 028 (one box for all, no choice).
  - The boxes chosen; raw measures; the correlation between the T1 and FLAIR reads' out-of-fold errors (which says
    where the noise check's power applies).
  - The 80,000-step codes if the 160,000-step codes are used, or the reverse.
- **What follows.**
  - **R223a "overstates", R223b "level" or "above":** the per-box codes hold what both scans show.
    - Their shortfall against the T1 components (stages 213 to 218) is the theory's prediction, not a training
      failure.
    - The FLAIR read becomes the bar for T1–FLAIR codes on targets measured on T1, and the write-up uses it.
    - "Above" by more than VENT's lead also says the T1-view code keeps some of T1's own part.
  - **R223a "overstates", R223b "below":** the codes fall short even of what both scans show. More training or width
    is the open lever (stage 218 says whether training still helps).
  - **R223a "no different" or "FLAIR reads more":** FLAIR holds as much at these boxes. The T1 bar stands, and the
    pairing does not explain the deep-grey shortfall.
  - **In every case:** in the theory, the content is what the paired scans share. For anatomy one scan shows better,
    the lever is the partner scan, not the loss: a partner that shows it, such as the same person's T1 from another
    visit. The user decides.
- **Limits (before any result):**
  - The FLAIR read is the theorem's value only under its assumptions (noise-free, invertible scans). Real FLAIR is
    coarser; then the FLAIR read bounds what the two scans share, which is still all a T1–FLAIR code can hold.
  - A better reader could read more from either scan. The two bars use the same reader. The codes against the bar mix
    the representation with the reader; VENT is described for that.
  - A code narrower than the content (32 units against a box's anatomy) is not promised "all", so the theory allows
    "below". It does not allow "above", beyond the reader's advantage.
- **Run.** One Run:ai CPU job (32 CPUs, 64–128 GB, as stage 212), submitted only with the user's OK. Stage 218's
  exports exist (its three runs were DONE at 15 Dec 17:46). Only `score.json`, `rules.txt` and the log come back,
  each checked for a subject ID.

#### Stage 223 built, tested and dry-run (15 Dec 18:36, this session; not submitted: needs the user's OK)

- **Files** (sha256, first 12): d51990561465 score223.py; 74947560cd53 test_score223.py; 7baa6c9865ce job_s223.sh; 93207f419710 submit_s223.sh; cbac5b7e76c9 wait_s223.sh; 96dffe4df5a4 stage212_score.json; bdc90e3757a0 stage156_score.json; .
- **`score223.py`** reuses stages 156, 179, 212, 213 and 218's modules unchanged. It differs from the rules' wording in
  two places, both stricter:
  - the masks' check recomputes stage 156's reads from the bank's own T1 and FLAIR voxels (64 components and the
    readout), not from stage 156's cached features, so it checks the FLAIR files themselves;
  - the code check covers every code read stages 218 and 216 recorded (160,000- and 80,000-step T1 views, 160,000-step
    FLAIR view from stage 218; 80,000-step FLAIR view from stage 216), not only the T1 views.
- **The codes:** stage 218 read "no different" for MTL and DGM (copied back 15 Dec 18:09), so R223b reads the 160,000-step codes.
  The job makes the same choice itself from stage 218's `score.json`.
- **`test_score223.log` passes:**
  - the verdicts on either side of .02; the codes' length follows stage 218's verdicts and needs them;
  - end to end on stage 214's stand-ins, with stage 218 and 216 reports made by their own scorers: the masks, the T1
    boxes and the codes all recompute exactly;
  - each check bites: moved stage 212, 156 and 218 reads, a stopped stage 218 report, a missing set, an unmet FLAIR
    VENT check, and noise in place of the bank's FLAIR. The last was added because the stand-in's FLAIR is an exact
    linear flip of its T1, so both scans read alike and the first run could not tell a FLAIR path that read T1.
- **Dry run (`DRY=1 bash submit_s223.sh`) passes:** every input exists on the cluster; the cluster's stage 212, 216
  and 218 `score.json` equal the PC's; the modules the job imports equal the PC's; no burden-s223 job and no
  `adni/stage223` exist. Nothing copied or submitted.
- **Submitted 15 Dec 18:37** as `burden-s223` (one CPU job, 32 cores, 64–128 GB) with the user's OK ("Submit it"). The
  read-only checks passed again; copied with checksums into the cluster's `stage223/`: score223.py (d51990561465),
  job_s223.sh (7baa6c9865ce), stage212_score.json (96dffe4df5a4), stage156_score.json (bdc90e3757a0). No ADNI data
  moved. `wait_s223.sh` watches it (PID in `run/wait.pid`) and copies back score.json, rules.txt and the log.

#### Stage 223 read (15 Dec 18:57; copied back by `wait_s223.sh`, no subject IDs; 1,019 subjects)

- **Checks all pass:** subjects rebuilt; the masks recompute stage 156 exactly (MT-MTL T1/FLAIR .0832/.0428, DG-DGM
  .1372/.0581); the T1 boxes recompute stage 212 (0.0); the codes recompute stages 218 and 216 (72 reads, 0.0); FLAIR
  VENT raw .61 (need .30). Codes: 160,000 steps (stage 218 "no different").
- **R223a: "the T1 bar overstates the content bar" for MTL and DGM.** Own parts, boxes chosen on training folds:
  - MTL: T1 .094, FLAIR .037, difference +.057 [+.043, +.072].
  - DGM: T1 .136, FLAIR .062, +.074 [+.051, +.099].
  - VENT (described): .168 against .152, +.016 [−.003, +.035], level, as the anatomical masks predicted.
  - The out-of-fold errors correlate .88–.94, where the noise check's power for gaps this size is about 1.
- **R223b: "above" for MTL (3 of 3) and DGM (2 of 3).** T1-view code minus the FLAIR read:
  - MTL: +.064, +.067, +.065, all above.
  - DGM: +.043 and +.031 above; s2 +.023 [−.002, +.049] level.
  - VENT (described): +.068, +.050, +.036.
- **Expectations met:** both. MTL's FLAIR read (.037) is lower than the masks' (.043); the temporal-horn worry did
  not hold.
- **Described:**
  - **The two views' codes differ (theory: zero).** T1-view minus FLAIR-view: MTL +.024 to +.030, DGM +.042 to +.048,
    VENT +.011 to +.040; 8 of 9 above.
  - **FLAIR-view code against the FLAIR read:** MTL above (+.035 to +.040); DGM level, level, below (−.003, −.012,
    −.024); VENT above (+.022 to +.028).
  - **Mean of the two views against the FLAIR read:** MTL above (+.059 to +.068); DGM level in all three.
  - **80,000-step codes:** same pattern (MTL above in 3, DGM above in 2, s2 level).
  - **Boxes:** MTL all pick box 214. For DGM, T1 picks 121 and FLAIR picks 028. At box 121, FLAIR reads DGM .045
    against T1's .136; at 028, .062 against .146.
- **Reading by the rules ("overstates" with "above"):**
  - *Suspended 15 Dec 22:29: the FLAIR read mixes FLAIR's contrast with FLAIR's registration (the caveat below), so
    "the FLAIR read is the bar" and "the shortfall is what a T1–FLAIR code is expected to show" are not established.*
  - The per-box codes hold at least what both scans show. Their DGM shortfall against the T1 components (stages 213
    to 218) is what a T1–FLAIR code is expected to show, not a training failure. The FLAIR read is the bar for
    T1–FLAIR codes on targets measured on T1.
  - "Above by more than VENT's lead" does not hold: the leads over FLAIR on MTL (+.064 to +.067) are about VENT's
    (+.036 to +.068), and on DGM (+.023 to +.043) they are smaller. So the rule's sign that the T1-view code keeps
    T1's own part is not met.
- **What the result does not settle (post hoc, described):**
  - The two views' codes are not equal, which the theory says they should be. On DGM the T1-view code's lead over the
    FLAIR read (+.023 to +.043) is the size of the gap between the two views' codes (+.042 to +.048). Also, the
    FLAIR-view code sits level with the FLAIR read.
  - Two plain explanations fit and this stage cannot separate them: the alignment is incomplete, so the T1-view code
    keeps some of T1's own deep-grey part; or the FLAIR encoder reads FLAIR less well than the T1 encoder reads T1.
  - Either way, a claim that the codes hold more of the deep grey than FLAIR shows would rest on this gap. The safe
    claim is "at least the FLAIR read".
- **Next (the rules' "in every case"):** for anatomy that T1 shows and FLAIR barely shows, the lever is the partner
  scan, not the loss: for example, the same person's T1 from another visit. The user decides.

#### Caveat (15 Dec 22:29): in each subject the bank's T1 and FLAIR do not cover the same tissue

- **The pipeline:** each scan was registered rigidly to the MNI T1 template on its own (`reg_aladin`, block matching;
  `LONGITUDINAL_PROPOSAL.md`: "Each modality is registered to MNI on its own"). The FLAIR went across contrasts and
  was never registered to its own T1. So a box's FLAIR voxels hold tissue offset from its T1 voxels, by a different
  amount in each subject. The readout's choosing different boxes (DGM: T1 box 121, FLAIR box 028) is not the issue:
  at one fixed box the gaps hold (box 121: T1 .136, FLAIR .045; T1-view code .085–.108, FLAIR-view .045–.059).
- **Measured** (`align_check.py`, output `align_check.txt`; 150 random subjects of the 1,776 with one T1 and one FLAIR
  on the PC; aggregates only). Each FLAIR registered rigidly to its T1 by mutual information, starting from identity:
  - deep grey: median 1.36 mm (0.7 of a 2 mm bank voxel), 75th percentile 2.48, 90th 4.30; 34% at least 2 mm (one
    voxel), 13% at least 4 mm. Box 214 (MTL) median 1.20, box 121 1.41, box 028 1.32; whole brain 1.62;
  - no common direction (mean shift at the thalamus under 0.7 mm); spread largest up–down (sd 2.3 mm);
  - controls: repeatable from a 4 mm offset start within .03 mm; the fit on the brain's interior only agrees within .12 mm
    (the skull-strip edges do not drive it); a known 3 mm shift is recovered within .01 mm; the two brain masks'
    centres move with the fitted shift (r .87, .54, .71 per axis).
  - Against the criterion written before the run (aligned: median under 1 mm; misaligned: at least 2 mm): in between.
- **What it means for this stage:**
  - R223a compares T1 with a FLAIR that is less well placed. FLAIR's weaker contrast and its registration are mixed,
    so "the T1 bar overstates the content bar" may be partly an artefact of preprocessing.
  - The per-box codes are trained on pairs whose windows show slightly different tissue, so only what survives a
    1–4 mm offset can be shared. That limits fine detail (deep-grey and hippocampal boundaries) whatever the loss or
    the length of training, and the two views' codes cannot be equal.
  - Voxel components are more sensitive to sub-voxel shifts than the CNN codes, which may be why the FLAIR components
    read MTL at .037 while the FLAIR-view code reads .072–.077 (post hoc).
- **The test:** register each FLAIR to its own T1, rebuild the FLAIR half of the bank (the T1 half unchanged) and
  re-read R223a; then retrain the per-box codes. Not started; the user decides.
- **Caveat resolved by stage 227 (16 Dec 10:44).** On the bank rebuilt with each FLAIR aligned to its own T1 (stage 224
  under A1), the FLAIR read moves by +.003 (MTL) and +.005 (DGM), and R223a and R223b read the same (T1 bar overstates:
  +.053 / +.064; codes above the FLAIR read: MTL 3 of 3, DGM 2 of 3). The suspension of 15 Dec 22:29 is lifted; the
  reading above stands.
