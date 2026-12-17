# Stage 217: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 217: on ADNI, do stage 212's 256 boxes read the medial temporal and deep grey own parts better from their 1 mm T1 voxels than from their 2 mm voxels? (no training; one CPU job; rules written 15 Dec 12:45, before any of its code and before any result; the user asked "can we run PCA on a 1mm 256-parcel image to compare the 2mm PCA?")

- **Why.**
  - Stage 212: the 2 mm T1 components of the 256 boxes read MTL .094 and DGM .136 (box chosen on training folds), at
    the anatomical masks' level.
  - Stage 190 compared 1 mm and 2 mm voxels with the 16 GEO16 boxes: every read within about .01 ("1 mm does not
    help"). But 16 boxes are too coarse to see these structures (T1 reads .07 and .03 there), so it could not test
    MTL or DGM.
  - Plain expectation, before any result: no different. Each box's 64 components hold its largest variation, and a
    1 mm box has 8 times the voxels, so fine detail may sit beyond the 64 components (stage 190's caveat).
- **The boxes:** stage 212's GEO256, each 2 mm voxel split into its eight 1 mm voxels on the 1 mm bank's grid, with
  stage 190's offsets (amendment A1 there: the two banks' boxes are centred 1 mm apart on the two 181-voxel axes) and
  its functions, unchanged except that the wrap check covers 256 boxes.
- **The scans:** `adni/bank_n4_192` (stage 157's 1 mm bank: the same subjects in the same order as the 2 mm bank)
  against `adni/bank_n4_96`; T1 only.
- **Features and readout:** stage 212's, exactly. Each box's 1 mm T1 voxels give 64 components (stage 156's `pcs`,
  fitted on the training split) read by the fast readout; the box chosen on training folds among the 256. The 2 mm
  side is stage 212's GEO256, recomputed in the job.
- **Checks (the job stops if any fails):**
  - stage 156's subjects and targets rebuild exactly;
  - the two banks hold the same subjects in the same order in every split;
  - **alignment**, as stage 190's: for 8 training subjects, the 1 mm T1 averaged over 2×2×2 blocks on the 1 mm grid
    correlates with the 2 mm T1 at r ≥ .99 and better than with any one-voxel shift;
  - every 1 mm box holds exactly 8 times its 2 mm voxels;
  - the 2 mm components reproduce stage 212's GEO256 reads within .002.
- **Rule R217** (MTL and DGM own parts; the 1 mm family read against the 2 mm family read, paired, 95% interval
  from 1,000 subject resamples): **"1 mm reads more"** when at least .02 higher with the interval above zero; **"1 mm
  reads less"** when at least .02 lower with the interval below zero; otherwise **"no different"**.
- **Described:** VENT; raw measures; each box's 1 mm and 2 mm reads; the boxes chosen; the alignment numbers.
- **What follows.**
  - **More:** voxel size matters at this box size; the per-box codes are worth trying at 1 mm (the user decides).
  - **No different or less:** 2 mm stays the resolution for regional reads, as stages 157, 190 and 207 suggest.
- **Run.** One CPU-only Run:ai job (32 CPUs, 128 GB), about an hour. Only `score.json`, `rules.txt` and the log
  come back, each checked for a subject ID.

#### Stage 217 built, tested and submitted (15 Dec 12:57, this session)

- **Files:** `score217.py` (stage 190's grid offsets, alignment check and same-subjects check, unchanged; a wrap check
  for 256 boxes; stage 212's readout), `test_score217.py`, `job_s217.sh`, `submit_s217.sh`, `wait_s217.sh` (made
  from stage 212's), `stage212_score.json` (stage 212's aggregate report).
- **`test_score217.log` passes:** the verdict on either side of .02; end to end on stage 190's stand-in banks (offsets
  (−1, 0, −1), as the real banks; 1 mm boxes exactly 8 times the 2 mm; the 2 mm side reproduced exactly); a moved
  stage 212 read and a 2 mm bank moved by one voxel each stop the job.
- The read-only checks passed; code copied with checksums; no ADNI data moved. Submitted as `burden-s217` (CPU, 32
  cores, 96–128 GB); `wait_s217.sh` copies back `score.json`, `rules.txt` and the log.

#### Stage 217 read (15 Dec 13:08; `burden-s217` ran about 12:57–13:07)

- **Checks passed:** subjects rebuilt; the same subjects in both banks; grid offsets (−1, 0, −1), as stage 190; T1
  alignment r 1.0000 (best one-voxel shift .956); every 1 mm box exactly 8 times its 2 mm voxels (2,326,544 against
  290,818); the 2 mm side reproduces stage 212 exactly; no subject ID in `score.json`, `rules.txt` or the log.
- **R217: MTL no different; DGM no different.** Own parts, the box chosen on training folds:
  - MTL: 1 mm .087, 2 mm .094, gain −.007 [−.012, −.003];
  - DGM: 1 mm .133, 2 mm .136, gain −.003 [−.008, +.003];
  - VENT (described): .171 against .168.
  - Raw measures within .005 for all three groups.
- **The same boxes win** at both sizes (214 for MTL, 121 for DGM) in every fold.
- **What follows (the rules):** 2 mm stays the resolution for regional reads, as stages 157, 190 and 207 suggested.
  The caveat stands that 64 components of a 1 mm box may miss detail a trained reader could reach.
