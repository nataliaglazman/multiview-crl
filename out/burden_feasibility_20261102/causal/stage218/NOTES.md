# Stage 218: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 218: on ADNI, do the per-box T1–FLAIR InfoNCE codes read the medial temporal and deep grey own parts better after 160,000 training steps than after 80,000? (training: three GPU jobs, then one CPU job; rules written 15 Dec 13:35, before any of its code and before any result; the user said "let's double the training")

- **Why.** Stage 216: against 80,000 steps' own 40,000-step codes, no seed gained .02 (R216 no different), but over
  20,000 to 80,000 steps the codes gained slowly and steadily: DGM +.018 to +.027 (every interval above zero), MTL
  +.010 to +.016. At 80,000 steps MTL equals the boxes' T1 components (.095–.096 against .094), DGM reads .076–.097
  (components .136) and VENT .21 (.17). The contrastive task is still improving (val loss 1.55).
- **Expectation, before any result:** about +.01 for DGM per doubling, as before, so "no different" by the rule;
  MTL flat at the components' level.
- **The training:** each of stage 216's runs continues from its step-80,000 network (`adni/stage216/runs/s{seed}/
  model.pt`) to step 160,000, with stage 215's `box_continue.py` unchanged: every stage 213 setting; the draws
  continue exactly (the first 80,000 steps' draws replayed); Adam's moments and the loss scaler restart at step 80,001.
  Export: every bank subject's codes from both views, unshifted.
- **Readout:** as stages 212 to 216; the T1-view code, the box chosen on training folds among the 256.
- **Checks (the scoring stops if any fails):** stage 156's subjects and targets rebuild exactly; the boxes' T1
  components reproduce stage 212's reads within .002; the 160,000-, 80,000- and 20,000-step exports hold every bank
  subject and are finite; every seed's 160,000-step code reads VENT's raw measures at least .30.
- **Rule R218** (MTL and DGM own parts; each seed's 160,000-step code against its own 80,000-step code, paired, 95%
  intervals from 1,000 subject resamples): a seed **improves** when it reads at least .02 more with the interval above
  zero, and **declines** when at least .02 less with the interval below zero. Verdict per group: "longer training
  improves" (2 or 3 seeds), "longer training lowers it" (2 or 3 seeds), otherwise "no different".
- **Described:** the 160,000-step codes against the boxes' T1 components and against the 20,000-step codes; VENT; the
  FLAIR view; the training curves; the boxes chosen.
- **What follows.** "Improves": the codes keep gaining, and the user decides on further training. "No different":
  the readout's slow climb is too slow to matter; the per-box codes are written up at the length with the best reads
  so far. "Lowers it": training past 80,000 steps costs anatomy.
- **Run.** Three Run:ai GPU jobs (any GPU, about four hours each), then one CPU scoring job submitted by the watcher,
  on the user's instruction. Only `score.json`, `rules.txt` and the logs come back, each checked for a subject ID.

#### Stage 218 built, tested and submitted (15 Dec 13:41, this session)

- **Files:** `score218.py` (stage 216's `score216.py` with R218's comparison: 160,000 against 80,000 steps; described
  against 20,000 and the components), `test_score218.py`, `job_train218.sh` (runs stage 215's `box_continue.py`
  unchanged), `job_score218.sh`, `submit_s218.sh`, `wait_s218.sh`, `stage212_score.json`; made from stage 216's.
- **`test_score218.log` passes:** the verdicts; end to end on stage 214's stand-ins (the bar recomputes exactly); a
  moved stage 212 read and a missing set each stop the job.
- The read-only checks passed; code copied with checksums; no ADNI data moved. Submitted as `burden-s218-s42`,
  `-s1`, `-s2`; `wait_s218.sh` submits `burden-s218-score` once all three are DONE.

#### Stage 218 result (scored on the cluster, copied back 15 Dec 18:09; read 15 Dec 18:09, this session)

- **R218 MTL: no different. R218 DGM: no different**, as expected before the result. Against each seed's own
  80,000-step code: MTL +.007 [+.001, +.013], +.008 [.000, +.016], +.005 [−.001, +.012]; DGM +.008 [+.001, +.015],
  −.003 [−.020, +.015], +.010 [−.004, +.024]. No seed moves .02.
- **At 160,000 steps, against the boxes' T1 components (described):**
  - MTL .101–.104 against .094 (+.007 to +.010, every interval crossing zero): level with the components;
  - DGM .085–.105 against .136 (−.031 to −.051, every interval below zero): still short;
  - VENT .187–.220 against .168 (+.019 to +.052, every interval above zero): ahead.
- **Against 20,000 steps:** MTL +.017 to +.021 and DGM +.024 to +.033, every interval above zero. Eight times the
  training buys about .02–.03.
- VENT against 80,000 steps: s42 +.007, s1 −.004, s2 −.023 (interval below zero). Described only.
- The FLAIR view's code reads less than the T1 view's: MTL .072–.077, DGM .038–.059.
- Acquisition at the chosen box: the code .055–.062, the components .029–.039.
- Boxes chosen: MTL box 214 in every fold and seed; DGM box 121, except s1 (box 028, its left twin, in 3 of 5 folds).
- Training: validation loss 1.41–1.43 (1.55–1.58 at step 81,000); top-1 .84–.85 on validation subjects and .80–.84 on
  training subjects, so no memorisation.
- Checks pass: subjects rebuilt; the bar recomputes stage 212's reads exactly (largest difference 0); every code set
  complete and finite; VENT raw .66 in every seed (need .30).
- **What follows, as written:** "no different" means the readout's slow climb is too slow to matter. The per-box codes
  are written up at the length with the best reads so far, 160,000 steps (MTL and DGM at least as high as at 80,000 in
  two of three seeds). Stage 221's rule, fixed before this result, takes the 160,000-step codes (no verdict reads
  "lowers it").
