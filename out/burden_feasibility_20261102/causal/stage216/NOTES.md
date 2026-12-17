# Stage 216: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 216: on ADNI, do the per-box T1–FLAIR InfoNCE codes read the medial temporal and deep grey own parts better after 80,000 training steps than after 40,000? (training: three GPU jobs, then one CPU job; rules written 15 Dec 11:04, before any of its code and before any result; the user said "yeah let's do that" to continuing the runs to 80,000 steps to check the deep-grey trend)

- **Why.** Stage 215 took stage 213's runs from 20,000 to 40,000 steps. MTL moved +.001 to +.005. DGM rose in all
  three seeds (+.007, +.012, +.023; mean about +.014) but only one cleared .02, and it is still .055 below the boxes'
  T1 components (.136). The contrastive task kept improving (val loss 2.13 to 1.80).
- **Expectation, before any result:** at most a small DGM gain (about +.01), nothing for MTL. Closing the gap to the
  components would need several more doublings at that pace.
- **The training:** each of stage 215's runs continues from its step-40,000 network (`adni/stage215/runs/s{seed}/
  model.pt`) to step 80,000, with stage 215's `box_continue.py` unchanged.
  - Every stage 213 setting is kept, and the draws continue their streams exactly (the first 40,000 steps' draws are
    replayed).
  - Adam's moments and the loss scaler restart at step 40,001, as they did at 20,001. (The script writes "stage":
    215 into the run's config; the run folder, `adni/stage216/runs/`, names the stage.)
  - Export: every bank subject's codes from both views, unshifted.
- **Readout:** stages 212 to 215's, exactly; the T1-view code, the box chosen on training folds among the 256.
- **Checks (the scoring stops if any fails):** stage 156's subjects and targets rebuild exactly; the boxes' T1
  components reproduce stage 212's reads within .002; the 80,000-step and 40,000-step exports hold every bank subject
  and are finite; every seed's 80,000-step code reads VENT's raw measures at least .30.
- **Rule R216** (MTL and DGM own parts; each seed's 80,000-step code against its own 40,000-step code, paired, 95%
  intervals from 1,000 subject resamples): a seed **improves** when it reads at least .02 more with the interval
  above zero, and **declines** when at least .02 less with the interval below zero. Verdict per group: "longer
  training improves" (2 or 3 seeds improve), "longer training lowers it" (2 or 3 decline), otherwise "no different".
- **Described:** the 80,000-step codes against the boxes' T1 components and against the 20,000-step codes (stage
  213); VENT; the FLAIR view; the training curves; the boxes chosen.
- **What follows.**
  - **Improves:** the per-box code keeps gaining with training. The user decides whether to train further.
  - **No different:** the readout has stopped moving with training; the per-box results are written up as they are.
  - **Lowers it:** training past 40,000 steps costs anatomy.
- **Run.** Three Run:ai GPU jobs (any GPU, about an hour each), then one CPU scoring job submitted by the watcher, on
  the user's instruction. Only `score.json`, `rules.txt` and the logs come back, each checked for a subject ID.

#### Stage 216 built, tested and submitted (15 Dec 11:11, this session)

- **Files:** `score216.py` (stage 214's `score_codes.py` copied with R216's comparison in place of stages 214 and
  215's, so their recorded scorer is unchanged), `test_score216.py`, `job_train216.sh` (runs stage 215's
  `box_continue.py` unchanged), `job_score216.sh`, `submit_s216.sh`, `wait_s216.sh`, `stage212_score.json`.
- **`test_score216.log` passes:** R216's verdicts on either side of .02; end to end on stage 214's stand-ins (the bar
  recomputes exactly); a moved stage 212 read and a missing set each stop the job. Stage 215's continuation test
  covers the trainer.
- The read-only checks passed; code copied with checksums; no ADNI data moved. Submitted as `burden-s216-s42`,
  `-s1`, `-s2`; `wait_s216.sh` submits `burden-s216-score` once all three are DONE.

#### Stage 216 read (15 Dec 13:30; continued 11:11–13:14, scored 13:14–13:30)

- **Checks passed:** subjects rebuilt; the bar recomputes exactly; twelve code sets complete and finite; VENT raw .66;
  no subject ID in `score.json`, `rules.txt` or the logs.
- **R216: MTL no different; DGM no different** (each seed's 80,000-step code against its 40,000-step code):
  - MTL +.009, +.005, +.015; DGM +.018, +.015, −.004. No seed reaches .02, although four intervals lie above zero.
- **Described, across the three lengths** (own parts, T1-view code; seeds 42, 1, 2):

  | Steps | MTL | DGM | VENT |
  |---|---|---|---|
  | 20,000 (213) | .085, .086, .081 | .072, .068, .057 | .206, .205, .210 |
  | 40,000 (215) | .085, .092, .081 | .079, .080, .080 | .198, .205, .208 |
  | 80,000 (216) | .095, .096, .096 | .097, .095, .076 | .213, .205, .211 |
  | T1 components | .094 | .136 | .168 |

  - Against 20,000 steps, 80,000 gains DGM +.025, +.027, +.018 and MTL +.010, +.010, +.016, every DGM interval above
    zero. The gain is slow and steady rather than absent.
  - Against the components at 80,000: MTL +.000 to +.002 (equal); DGM −.038, −.040, −.060 (intervals below zero);
    VENT +.04 (above zero).
  - The contrastive task kept improving (val loss 1.78 to 1.55; val top-1 .79 to .82–.83).
- **Reading:** by the rule, a 40,000-step doubling does not add .02. Over the two doublings from 20,000, MTL reached the
  components' level and DGM closed about a third of its gap. Closing the rest at this pace would take several more
  doublings.
