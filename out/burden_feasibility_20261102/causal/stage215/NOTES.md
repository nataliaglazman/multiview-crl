# Stage 215: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 215: on ADNI, do stage 213's per-box T1–FLAIR InfoNCE codes read the medial temporal and deep grey own parts better after 40,000 training steps than after 20,000? (training: three GPU jobs, then one CPU job; rules written 15 Dec 07:10, before any of its code and before any result; the user said "let's continue the ADNI training to see if it improves")

- **Why.**
  - Stage 213's contrastive task was still improving at step 20,000: over the last 5,000 steps the val loss fell from
    2.32 to 2.13–2.19 and the val top-1 rose from .72 to .74–.75.
  - Its codes read MTL .081–.086 and DGM .057–.072 (the boxes' T1 components .094 and .136).
  - Earlier evidence says longer training does not change parcel codes' reads: stage 179 (ADNI, 20,000 against
    40,000 steps) and stage 172 (synthetic, 40,000 against 80,000).
  - Expectation, written before any result: no different for MTL. If stage 213's explanation holds (the code keeps
    what both scans show), DGM falls further rather than rising.
- **The training:** each of stage 213's three runs continues from its step-20,000 network (`adni/stage213/runs/
  s{seed}/model.pt`) to step 40,000, with every stage 213 setting unchanged.
  - The batch, box and shift draws continue their streams exactly: the job replays the first 20,000 steps' draws
    before training on.
  - Stage 213 did not save Adam's moments or the loss scaler, so both restart at step 20,001. This is the one
    difference from an unbroken 40,000-step run.
  - Records every 1,000 steps, as stage 213. New run folders (`adni/stage215/runs/`); stage 213's are not touched.
  - Export: every bank subject's codes from both views, unshifted, as stage 213.
- **Readout:** stage 212's and 213's, exactly; the T1-view code, the box chosen on training folds among the 256.
- **Checks (the scoring stops if any fails):** stage 156's subjects and targets rebuild exactly; the boxes' T1
  components reproduce stage 212's reads within .002; the 40,000-step and 20,000-step exports hold every bank subject
  and are finite; every seed's 40,000-step code reads VENT's raw measures at least .30.
- **Rule R215** (MTL and DGM own parts; each seed's 40,000-step code against the same seed's 20,000-step code,
  paired, 95% intervals from 1,000 subject resamples):
  - a seed **improves** when it reads at least .02 more with the interval above zero, and **declines** when it reads
    at least .02 less with the interval below zero;
  - **verdict per group:** "longer training improves" (2 or 3 seeds improve), "longer training lowers it" (2 or 3
    decline), otherwise "no different".
- **Described:** the 40,000-step codes against the boxes' T1 components (R213's test again); VENT; the FLAIR view;
  the training curves; which boxes are chosen.
- **What follows.**
  - **Improves:** the per-box codes were under-trained. Stages 213 and 214 would then be rerun at the longer length
    (the user decides).
  - **No different:** 20,000 steps is enough for the readout, as stages 172 and 179 found.
  - **Lowers it:** training longer pushes the code further toward what both scans share, as stage 213's explanation
    predicts for DGM.
- **Run.** Three Run:ai GPU jobs (any GPU, about an hour each), then one CPU scoring job submitted by the watcher, run
  on the user's instruction. Only `score.json`, `rules.txt` and the logs come back, each checked for a subject ID.

#### Stage 215 built, tested and submitted (15 Dec 07:22, this session)

- **Files:** `box_continue.py` (21a3677ed64a; imports stage 213's `box_infonce.py` unchanged), `test_box_continue.py`,
  `job_train215.sh`, `job_score215.sh`, `submit_s215.sh`, `wait_s215.sh`; scoring by stage 214's shared
  `score_codes.py` (e317ebe118d9, `--stage 215`).
- **`test_box_continue.log` passes:** on stage 213's toy, a run continued from step 60 to 120 sees the same boxes,
  subjects and shifts at every step as an unbroken 120-step run; it starts from the source's network; records continue
  the step count; stage 213's export reads it.
- The read-only checks passed (stage 213's runs and exports present; its code on the cluster the PC's); code copied
  with checksums; no ADNI data moved. **Submitted 07:22** on the user's instruction as `burden-s215-s42`, `-s1`,
  `-s2` (one GPU each). `wait_s215.sh` submits `burden-s215-score` (CPU) once all three are DONE.

#### Stage 215 read (15 Dec 08:55; continued 07:22–08:2x, scored about 08:30–08:44)

- **Checks passed:** subjects rebuilt; the bar recomputes exactly; nine code sets complete and finite; VENT raw
  .66–.67; no subject ID in `score.json`, `rules.txt` or the logs.
- **R215: MTL no different; DGM no different.** Each seed at 40,000 steps against itself at 20,000:
  - MTL +.001, +.005, +.001 (.081–.092 at 40,000);
  - DGM +.007, +.012, +.023 (only seed 2 clears .02 with its interval above zero); .079–.080 at 40,000, still .055
    below the components (.136).
- The contrastive task kept improving (val loss 2.13 to 1.80; val top-1 .75 to .79); the reads barely moved, as
  stages 172 and 179 found. The expectation that DGM would fall was wrong: it rose slightly.
- Against the components at 40,000 steps: VENT +.03 to +.04 (intervals above zero), MTL −.003 to −.013 (cross zero),
  DGM −.055 (below zero).
- **What follows (the rules):** 20,000 steps is enough for the readout.
