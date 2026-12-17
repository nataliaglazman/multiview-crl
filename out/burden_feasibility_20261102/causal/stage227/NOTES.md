# Stage 227: rules and readings

Claimed 16 Dec about 08:50 by desktop session 1434213d, after stage 224 under A1 (1,740 of 1,776 FLAIRs aligned to their own
T1); the user chose "Use it, drop the 13".

### Stage 227: the 2 mm bank's FLAIR half rebuilt from the aligned FLAIRs, and stage 223's FLAIR read redone on it (no training; rules written 16 Dec about 08:53, before any code or result)

- **Why.** Stage 223's reading is suspended: the bank's FLAIR sits a median 1.4 mm off its T1 at the deep grey (stage
  224: 31% at least one 2 mm voxel), so the FLAIR read mixes contrast with registration. Stage 224 aligned the FLAIRs.
  This stage puts them into the bank and asks the questions again.
- **The bank** (`bank227.py`, one CPU Run:ai job; writes `adni/bank_n4_96_coreg/` on the cluster):
  - the subjects and row order of `adni/bank_n4_96`, per split, minus the subjects stage 224 held back that the bank
    holds (the user's "drop the 13": held back under A1 with mask Dice at least .9; the other 23 held back are already
    excluded by the bank's Dice rule). Subjects the old bank excluded by Dice are **not** added, though alignment
    would now let some pass: the rows stay matched;
  - T1 rows copied from the old bank (not recomputed), so the T1 half equals the old bank's rows exactly;
  - FLAIR rows recomputed from the aligned FLAIR and its aligned mask with `adni_bank.py`'s own `prepare` (N4 inside
    the mask, 2 mm block means over brain voxels, centre 96³ box, z-scored over the brain; the old bank's settings
    from its `bank_meta.json`);
  - the residual arrays and bases rebuilt by the cluster's `residual_bank.py BANK t1 flair`, as for the old bank (the
    T1 residual changes slightly, since its 16 components are fitted on up to 13 fewer training subjects). The
    re-read below does not use them; a retraining stage would.
- **Gates (each stops the job):**
  - G1, the pipeline is the old bank's: `prepare` on the **original** FLAIR reproduces the old bank's row for 24
    subjects (8 per split, seed 227): largest absolute difference under .01 (z units) in all 24. The share exactly
    equal is described.
  - G2, rows matched: the new ids are the old ids minus the dropped, in order; each dropped subject is on stage 224's
    held-back list; every kept subject has an aligned FLAIR in `ADNI_flair_on_t1/` (sha256 equal to the PC's, checked
    at the copy); the T1 rows equal the old rows byte for byte.
  - G3, the alignment reaches the bank: over the kept subjects, the median 2 mm-box Dice of the T1 and FLAIR brain
    voxels (non-zero) rises against the old bank.
- **The re-read** (`score227.py`, same job after the bank; stage 223's readout code reused unchanged):
  - **Subjects:** stage 156's 1,019, rebuilt exactly as stage 223 rebuilt them, minus any dropped subject among them
    (the count is reported).
  - **Pass 1, parity on the old bank with all 1,019 subjects:** stage 223's checks (the masks recompute stage 156's
    reads; the boxes' T1 components recompute stage 212's), and the boxes' FLAIR read recomputes stage 223's family
    reads within .002. This proves the scorer copy before anything new is read.
  - **Pass 2, matched subjects:** each box's components (64) fitted on the same training rows (the new bank's
    training subjects) for three sources: T1 (new bank; equals old), FLAIR as stored (old bank) and FLAIR aligned (new
    bank). Folds, readout, the training-fold box choice and the paired bootstrap as stage 223 (seed 223, own parts).
  - The per-box codes: stage 218's 160,000-step exports (stage 223's choice), T1-view, as exported (trained on
    unaligned pairs; read with the old bank's row map, which only locates subjects).
- **Rules** (own parts, MTL and DGM; "up/above": at least .02 with the paired 95% interval above zero; "down/below": at
  least .02 less with it below zero; else "no different / level"):
  - **R227a, does alignment change the FLAIR read?** aligned FLAIR minus stored FLAIR.
  - **R227b, stage 223's R223a on aligned FLAIR:** T1 read minus aligned FLAIR read ("the T1 bar overstates the
    content bar" when above).
  - **R227c, stage 223's R223b on aligned FLAIR:** each seed's T1-view code against the aligned FLAIR read; the
    verdict is the call shared by 2 of 3 seeds, else "mixed".
  - Described: VENT for all three; stage 223's other comparisons (FLAIR-view code, mean code) against the aligned read;
    the same three rules on the stored FLAIR over the matched subjects (to separate the alignment from the dropped
    subjects).
- **Noise.** Stage 223's noise check (`causal/stage223/noise223.py`: the .02 rule fires in 0–4% of nulls at n = 1,019)
  covers R227b and R227c. R227a compares two reads of nearly the same images on the same subjects and folds, whose
  errors correlate far more than T1 against FLAIR, so its paired interval is narrower and a .02 gain by chance is
  less likely; no new simulation.
- **Expectation (before results), low confidence:** R227a up for DGM by about .01–.03 (alignment removes up to a voxel
  of mismatch where FreeSurfer's deep grey is small), no different for MTL; R227b still above for both (FLAIR shows
  deep grey weakly whatever its alignment); R227c above for MTL, level or above for DGM, as before.
- **Limits.** The per-box codes were trained and exported on unaligned pairs; whether training on aligned pairs
  changes them is the next stage (retrain stage 213's per-box code on `bank_n4_96_coreg`), not this one. The FLAIR is
  interpolated once more (stage 224). The 1 mm bank (`bank_n4_192`) is not rebuilt here.
- **Data.** Aligned FLAIRs are copied to `/nfs/home/nglazman/data/ADNI_flair_on_t1/<subject>/t2/` (the 1,740 applied
  subjects' FLAIR, mask and transform; data going to the cluster, as the user chose). The new bank, its manifest and
  ids stay on the cluster. Only `score.json`, `rules.txt` and the log come back, each checked for subject IDs.

#### Built and tested (16 Dec 09:55; nothing submitted)

- **Data on the cluster (09:00):** the 1,740 aligned subjects' FLAIR, mask and transform (5,220 files, 8.9 GB) in
  `/nfs/home/nglazman/data/ADNI_flair_on_t1/`, sha256 equal on both machines for every file; T1 links to the cluster's
  originals (3,480, none broken); `held_back_A1.txt` beside them.
- **`test_bank227.log` passes** (synthetic NIfTI subjects, N4 on): the original FLAIRs recompute the old rows exactly
  (8 of 8, difference 0); the held-back subject the bank holds is dropped and one outside it changes nothing; T1 rows
  copied exactly; box Dice .934 to 1.000; a moved old row (G1), an aligned FLAIR that is a link or lacks its transform,
  a missing aligned subject, worse-aligned FLAIRs (G3) and a non-empty output each stop the build, writing nothing.
- **`test_score227.log` passes** (stage 223's stand-in world): pass 1 recomputes stage 156's mask reads and a stage 223
  report made by score223 exactly; with the FLAIR unchanged, aligned and stored FLAIR read identically (R227a gain 0,
  interval [0, 0]) on 109 matched subjects; with noise in the new bank's FLAIR only the aligned source moves (T1 and
  stored FLAIR read exactly as before); moved stage 223 and 156 reads, a reordered new bank, a missing code set and a
  mislabelled view each stop the job. The first noise check (R227a lower) was wrong for the stand-in, whose own parts
  read nothing at n = 109; replaced by the wiring check before any real result.
- **Tests must run single-threaded** (`MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`): stage 223's own test fails on the PC
  otherwise (a .0067 stand-in difference flips a grid tie) and passes with it. The cluster job pins one thread.
- **Dry run (`DRY=1 bash submit_s227.sh`, 09:50) passes:** aligned root and held-back list as copied; stage 223's
  score.json, stage 156's copy, the parcels, crops, `adni_bank.py` and every module equal on both machines; every input
  exists; Run:ai lists jobs; no burden-s227 job, `adni/stage227` or `adni/bank_n4_96_coreg`. Nothing copied or
  submitted.
- **Files** (sha256, first 12): 4b06b2545ef4 bank227.py; 7592cd0e012d score227.py; 3be7ccf0cd6f test_bank227.py; f8581d0a5ac9 test_score227.py; 3c5d1ab4d8fc job_s227.sh; 361b12aeea9f submit_s227.sh; 63345d749316 wait_s227.sh; 

#### Submitted (16 Dec; the user: "Submit it")

- **09:55 `burden-s227`: failed at the module check, before any data was read or written.** The training image has no
  SimpleITK; earlier N4 jobs took it from the user site on /nfs that `runai_job.sh` installed it into
  (`/nfs/home/nglazman/.pyuser/py312`, SimpleITK 2.5.8). `job_s227.sh` now sets `PYTHONUSERBASE` to it; the submit
  and wait scripts take the job name (`JOB`) and give each job its own log. `adni/stage227` was empty and no bank
  was written.
- **10:03 `burden-s227b`** (same OK; same job with that fix): modules as expected (SimpleITK 2.5.8); rows dropped
  9 / 1 / 1 (train / val / test; 11 of the 13 are in the bank), 1,541 aligned FLAIRs; **G1 passes: 24 of 24 original
  FLAIRs recompute the old rows exactly** (difference 0). `wait_s227.sh` (JOB=burden-s227b) copies back bank.json,
  score.json, rules.txt and the log.

#### Stage 227 read (16 Dec 10:44; `burden-s227b` ran 10:03–10:39; `run/bank.json`, `run/score.json`, `run/rules.txt`, `run/logs/`; no subject ID in any)

- **Gates pass.** G1: 24 of 24 original FLAIRs recompute the old rows exactly. G2: rows matched (11 dropped from the bank:
  9 / 1 / 1), T1 rows equal. G3: box Dice of T1 and FLAIR brain voxels, median .966 to .973 (10th percentile .940 to
  .955); the FLAIR rows moved a mean .078 z per voxel. Pass 1: the masks recompute stage 156 and the boxes recompute
  stage 223 exactly (difference 0). Pass 2: 1,014 matched subjects (5 of stage 156's 1,019 dropped).
- **R227a, alignment and the FLAIR read: no different** for MTL (+.003 [−.007, +.013]) and DGM (+.005 [−.009, +.019]);
  VENT +.017 [−.003, +.036], described. Own-part reads, stored to aligned: MTL .046 to .049, DGM .067 to .072, VENT .157
  to .174.
- **R227b, stage 223's R223a on aligned FLAIR: the T1 bar overstates the content bar**, for MTL (+.053 [+.039, +.068])
  and DGM (+.064 [+.042, +.088]); VENT level (+.002). On the stored FLAIR over the same subjects: +.056 and +.069.
- **R227c, stage 223's R223b on aligned FLAIR: above** for MTL (3 of 3: +.057 to +.066) and DGM (2 of 3: +.043, +.031;
  s2 +.019, interval crosses zero).
- **Reading.** Aligning each FLAIR to its T1 leaves the boxes' FLAIR read where it was, and stage 223's two readings
  stand on the aligned bank, with gaps within .005 of the stored FLAIR's. The 1.4 mm misregistration is not what makes
  FLAIR read MTL and DGM less than T1. **Stage 223's suspension is lifted:** claim "the per-box codes hold at least
  what the FLAIR scan shows", as stage 223 read.
- **Expectation** (DGM up .01–.03) wrong: +.005. Plain reason, not tested: a box is many voxels across, so a shift of
  about one voxel changes little of what its 64 components hold. By the same reasoning, retraining the per-box codes on
  aligned pairs is unlikely to move them much; the aligned bank (`adni/bank_n4_96_coreg`, residuals built) is there if
  the user wants that checked, or for any finer-scale T1–FLAIR work.
- Described: the FLAIR-view codes sit below the aligned FLAIR read on DGM (−.011 to −.036) and the T1-view codes below
  the T1 read on DGM (−.021 to −.045), as in stage 223.
