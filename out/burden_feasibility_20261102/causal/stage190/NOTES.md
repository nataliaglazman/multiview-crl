# Stage 190: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 190: on ADNI, do the 16 GEO16 regions' 1 mm voxels carry more of their regions' anatomy than their 2 mm voxels? (no training; one CPU job; rules written 12 Dec 09:33, before any of its code and before any result; the user said "Oh yeah we need to run it on1mm!!", then chose "Check only, decide later": this CPU check first, no 1 mm trainer work until it is back, picking that option being the OK to submit it once these rules exist)

- **Why.**
  - Stage 179 (2 mm): the trained GEO16 blocks read their regions no differently from the regions' 64 voxel
    components (A179, median gain +.028). Neither reads anything region-specific beyond whole-brain volumes and
    ventricles. The medial temporal lobe, cortical thickness, deep grey matter, white-matter lesions and asymmetry are
    at most .05 in every region, for both.
  - One candidate cause is the voxel size. Training parcel blocks at 1 mm needs a trainer change: about 127 GB of
    training scans would have to leave the GPU. It also needs roughly 2–4 GPU-days per seed. Before that, this stage
    checks whether the regions' 1 mm voxels carry more than their 2 mm voxels.
  - Evidence before this stage (described, not part of the rule):
    - Stage 180's 1 mm and 2 mm whole-brain codes read the measures' own parts within +.01 of each other. The
      exception is lesion load (ST128SV) in the contrastive code: .04 at 2 mm, .15 at 1 mm.
    - Stage 130 found cortical thickness unresolved at 2 mm and 3 mm, even read from every voxel.
- **What changes: only the voxel size.**
  - **The regions:** stage 156's GEO16 map (`work/parcels.npz`, 96³ at 2 mm). Each 2 mm voxel is split into its eight
    1 mm voxels, so each region covers the same tissue at both sizes.
  - **The 1 mm scans:** `adni/bank_n4_192` (stage 157). It has the 192 mm field, the subjects and the order of the
    2 mm bank `adni/bank_n4_96`.
  - **Features:** per region and view, the training subjects' top 64 components of the region's voxels (stage 156's
    `pcs`, unchanged), applied to stage 156's 1,019 subjects.
  - **Readout:** stage 156's `read_crop`, unchanged: kernel R², cross-fitted, of each FreeSurfer group's raw measures
    and unique parts, on stage 156's targets. The lower of the two views is taken.
  - **The 2 mm side:** stage 156's GEO16 step A, recomputed in the same job from its cached inputs. The job stops
    unless it matches `GEO16.json` within .02, as stage 179's job did.
- **Checks inside the job (it stops if any fails):**
  - stage 156's subjects and targets rebuild exactly (stage 179's `subjects_156`);
  - the two banks hold the same subjects in the same order in every split;
  - **alignment:** for 8 training subjects per view, the 1 mm scan averaged over 2×2×2 blocks must correlate with
    the 2 mm scan at r ≥ .99 over the 2 mm brain voxels. It must also match better unshifted than shifted by one
    1 mm voxel along any axis. This shows the split regions sit on the same tissue;
  - each 1 mm region holds exactly 8 times its 2 mm voxel count.
- **Rule R190: do the 1 mm voxels read more of the regions' anatomy?** Entries are the (region, group) pairs read at
  ≥ .10 at either voxel size, on unique parts, lower view. Gain is 1 mm minus 2 mm.
  - **(a) New regional anatomy:** the pairs that reach .10 at 1 mm in the five groups no region reads at 2 mm. Those
    are the medial temporal lobe (MTL), cortical thickness (THICK), deep grey matter (DGM), white-matter lesions (WMH)
    and asymmetry (ASYM).
  - **(b) More of what 2 mm reads:** the median gain over the entries, and the share of entries gaining.
  - **Verdict:**
    - **1 mm helps:** (a) has at least 2 pairs, or (b)'s median gain is at least .05 with at least 2/3 of the
      entries gaining;
    - **1 mm does not help:** (a) has no pair, and (b) falls short of that;
    - **unresolved:** otherwise (exactly one pair in (a), and (b) short).
- **What follows.**
  - "Helps": training stage 179's parcel blocks at 1 mm is supported. The trainer work and every submission still
    need the user's OK.
  - "Does not help" or "unresolved": this check gives no reason to train 1 mm parcels. The result goes to the user.
- **Described:**
  - the raw reads, 1 mm against 2 mm, by group;
  - each group's best region at each size;
  - the scanner (acquisition) read from the 1 mm and 2 mm components;
  - the alignment numbers;
  - each region's voxel count at each size.
- **Limits (written before any result):**
  - 64 components hold a region's largest variation. A 1 mm region has 8 times the voxels, so fine detail may sit
    beyond its 64 components, where a trained readout could still reach it. "Does not help" weakens the case for 1 mm
    parcel training; it does not rule it out.
  - Stage 165 found that 256 components read less than 64 at 2 mm, so this stage keeps 64.
- **Expectation** (before any result; confidence moderate): 1 mm does not help. The likeliest gain is white-matter
  lesions in a region beside the ventricles, after stage 180's lesion gain at 1 mm. Thickness is the least likely.
- **Run and data.**
  - One CPU-only Run:ai job on the cluster (`burden-s190`, 16–32 cores, 64–128 GB). It reads the two banks and stage
    156's work folder, as stage 179's scoring did.
  - Per-subject data stays on the cluster. Only `score.json`, `rules.txt` and the log come back, each checked for
    subject IDs.
  - Files go under `causal/stage190/`.
- **Note 12 Dec 09:43, before any code ran on ADNI and before any result (found while writing stage 191's rules): ASYM cannot contribute to (a).** ASYM's region-specific part is near zero by construction: both of its inputs are columns of MTL and VENT, which the other groups include. Rule (a) stays as written. In practice it counts pairs in MTL, THICK, DGM and WMH.
- **Built 12 Dec 09:58, before any ADNI run or result.** Hashes: d8de6a371ca8 score190.py; c32fdf674fa2 test_score190.py; 5bff24b33ed7 job_s190.sh; cf8172880901 submit_s190.sh; 0e678037ef26 wait_s190.sh; 
  - `test_score190.py` passes (`test_score190.log`), on stand-ins with no ADNI data:
    - **The pipeline end to end:** a fake 1 mm bank (40³) and its exact 2 mm block means (20³), 112 subjects; a fake
      stage 156 work folder built with stage 156's own `geometric`, `crop_voxels`, `pcs` and `step_a`. Checks pass
      (alignment r 1.000 against .97–.98 for any one-voxel shift; 1 mm regions exactly 8 times the 2 mm ones), and the
      report holds every part.
    - **The alignment guard:** the same with the 2 mm bank built from scans moved by one voxel. The job stops on
      alignment.
    - **R190's verdicts** at their thresholds, on made-up reads.
    - The first run failed only because the test's subprocess lacked stage 156's folder on its path. That was fixed in
      the test; `score190.py` is unchanged.
  - `submit_s190.sh` prints a Run:ai login failure instead of stopping silently (found in stage 191's dry run).
  - **Waits:** for stage 191's result (the user asked for that check first) and for the Run:ai login on aicheadnode.
    Its dry run and submission come after.
- **Dry run 12 Dec 12:59** (while stage 191 runs; read-only checks, nothing copied or submitted, although the dry run's last line prints "submitted"). Every check passed: both banks and stage 156's work files present on the cluster; stage 156's modules and stage 179's `score179.py` equal to the PC's (region_adni.py as recorded); Run:ai lists jobs; no `burden-s190` job or `score.json` yet. Memory: `crop_voxels` reads the 1 mm bank in chunks of 64 subjects from a memory map, so the job holds the 16 regions' 1 mm voxels (about 2.3 million per view) rather than whole scans; the 64–128 GB request covers that. Submission waits for stage 191's result.
- **Submitted 12 Dec 13:10**, after stage 191's result (MTL and DGM "real": a second tool measures the region-specific parts the 2 mm codes miss). Under the user's "Check only, decide later" OK, with stage 191 first as the user asked. `score190.py` (d8de6a371ca8) and `job_s190.sh` (5bff24b33ed7) were copied with matching checksums; `burden-s190` is running on CPU; `wait_s190.sh` watches it.
- **Amendment A1, 12 Dec 13:35: the 1 mm regions sit on the bank builder's grid.** Written after the first submission stopped on its alignment check, and before any region was read at either voxel size.
  - **What happened.** `burden-s190` stopped at the alignment check, the same way on all seven of Run:ai's tries (13:10–13:27). T1 r was .90–.92 (best one-voxel shift .957); FLAIR r was .84–.89 (best .94). The threshold is .99. Nothing else was computed.
  - **Why.** Both banks are cut from the same registered 1 mm scans by `adni_bank.py`, but not on one grid.
    - The 2 mm bank averages 2×2×2 blocks of the 1 mm scan, then takes the centre 96³ box. The 1 mm bank takes the centre 192³ box.
    - On the two 181-voxel axes, centring pads the 2 mm grid by 3 voxels (6 mm) but the 1 mm grid by 5 mm. So 2 mm voxel i covers 1 mm voxels 2i − 1 and 2i on those axes, not 2i and 2i + 1. On the 217-voxel axis, both boxes start 12 mm in, so the grids agree.
    - Running `adni_bank.py`'s own `block_mean` and `centre_box` on the voxel indices of the 181 × 217 × 181 grid gives the same offsets: (−1, 0, −1).
    - The 2 mm bank also averages only the brain voxels of each block, counting a block as brain when at least half of it is. The check's plain means did not do that.
    - The build note's premise, that the 2 mm bank is the 1 mm grid's block means, was right about the averaging and wrong about the grid.
  - **What changes.**
    - **The 1 mm regions:** each 2 mm voxel's eight 1 mm voxels on the builder's grid. That is the split moved by one 1 mm voxel toward the start of the two 181-voxel axes. The offsets come from the banks' recorded input grid (`bank_meta.json`) through `adni_bank.py`'s arithmetic. Each region still holds exactly 8 times its 2 mm voxels. The job stops if a region would wrap around the box.
    - **The alignment check:** on that grid, the 1 mm scan averaged over the brain voxels of each block (`adni_bank.py`'s `block_mean`) must correlate with the 2 mm scan at r ≥ .99 over the 2 mm brain voxels. It must also beat the same blocks moved by one 1 mm voxel along any axis. The old grid's r is described.
    - **Unchanged:** rule R190, the features, the readout, the 2 mm side and the other checks.
  - **Expected:** r near 1 on the corrected grid. The banks should then differ only by each scan's z-scoring (linear) and float16 storage.
  - **Resubmission:** under the same OK (the user's "Check only, decide later"), as `burden-s190b` with log `stage190b.log`. The failed job and its log stay on the cluster. Its two code files move into `stage190/v1/` there, so nothing is deleted. The version that ran is kept in `causal/stage190/v1/`.
- **A1 built 12 Dec 13:57, before any read.** Hashes: b606ae63b9db score190.py; d2e0493436f1 test_score190.py; 51f647d2655c job_s190.sh; 960c0d6e1ef4 submit_s190.sh; cb7231e1f654 wait_s190.sh.
  - `test_score190.py` passes on stand-ins with no ADNI data:
    - **Geometry:** offsets (−1, 0, −1) on the real grid and on the stand-in grid, equal to what `adni_bank.py`'s own `block_mean` and `centre_box` do to voxel indices.
    - **End to end:** stand-in banks are now built by `adni_bank.py`'s own `block_mean`, `centre_box` and `standardize`, stored as float16, with boxes centred 1 mm apart as the real ones are. Alignment r is 1.0000 on the corrected grid; the best one-voxel shift gives .97 and the old grid .94–.95.
    - **Guard:** stops on a one-voxel shift.
    - **Verdicts:** pass at their thresholds.
  - The job also imports `adni_bank.py`, and the submit script checks it is the same file on both machines (b7caf3756144).
  - The watcher now reads Run:ai's Phase line. The old pattern could read a "not found" error as "failed" and "not found" at once.
  - **Dry run, just before submission:** every check passes.

#### Reading, 12 Dec 15:20 (`burden-s190b` ran 13:57–15:12; the rules above and amendment A1 are unchanged)

- **Checks passed:**
  - stage 156's 1,019 subjects and targets rebuilt exactly;
  - the two banks hold the same subjects in the same order;
  - the 2 mm step A matches `GEO16.json` within .02;
  - grid offsets are (−1, 0, −1), as A1 derived;
  - each 1 mm region holds exactly 8 times its 2 mm voxels (2 mm 16,348–19,844; 1 mm 130,784–158,752).
- **Alignment on A1's grid:** r 1.0000 for all 8 subjects in both views, as A1 expected.
  - T1: the best one-voxel shift gives .94–.96, the old grid .89–.92.
  - FLAIR: the best shift gives .92–.94, the old grid .83–.88.
- **R190: 1 mm does not help.**
  - **(a):** no pair in MTL, THICK, DGM, WMH or ASYM reaches .10 at 1 mm. The best are MTL .03, THICK .02, DGM .03 and WMH .04.
  - **(b):** two entries, both VENT: GEO16_02 reads .18 at 1 mm against .18 at 2 mm, and GEO16_14 .18 against .19. The median gain is −.004, and neither entry gains.
- **Described:**
  - Every read is within about .01 at the two sizes:
    - unique parts: the largest difference in any region and group is .025 (WMH, at reads below .05);
    - raw measures: the largest difference is .015; 71 pairs read at least .10, with median gain −.002 and 16 gaining.
  - Best region per group, 1 mm/2 mm:
    - unique parts: GLOBAL .10/.10, VENT .18/.19, MTL .03/.03, THICK .02/.02, DGM .03/.03, WMH .04/.05, ASYM .00/.00;
    - raw measures: GLOBAL .63/.63, VENT .69/.69, MTL .24/.25, THICK .12/.12, DGM .32/.32, WMH .32/.33, ASYM .34/.35.
  - Scanner (acquisition): the same at both sizes (median .05, max .11).
- **Expectation:** "1 mm does not help" was met. The likeliest gain, white-matter lesions beside the ventricles, did not appear (best .04 at 1 mm, .05 at 2 mm).
- **What it means.**
  - A region's 64 main components read the same anatomy at 1 mm as at 2 mm, nearly to the second decimal. The 1 mm voxels hold finer detail, but none of it reaches the 64 largest patterns of a region of 130,000–160,000 voxels. That is the limit written before the result.
  - With stage 191, the medial temporal lobe and deep grey matter anatomy is real and in the same scans. A second tool measures it from 1 mm images, yet a region's main components miss it at either voxel size. So, at the level of a region's main components, voxel size alone does not explain stage 179's blanks.
  - What separates the components from the second tool is how the voxels are read: 64 intensity patterns per region, against a segmenter that finds each structure's boundary. Stage 165 had already named the readout as the open candidate. At 2 mm, stage 156's anatomical crops separated only one group, VENT. This is a plain explanation, not tested here.
- **What follows (from the rules):** this check gives no reason to train 1 mm parcels. No trainer work has started; the user decides.
- **Limit (unchanged):** a trained 1 mm readout could still reach detail beyond the 64 components. Stage 180's trained 1 mm whole-brain codes read the measures' own parts within +.01 of the 2 mm codes. The exception is lesion load in the contrastive code: .04 at 2 mm, .15 at 1 mm (as the rules record).
- **Results:** `score.json` (355b8d8ddeb2), `rules.txt` (f499b2403627) and `logs/stage190b.log` (3e3967f64d6d) were copied back by `wait_s190.sh` after each was checked for subject IDs. None holds one.
