# Stage 214: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 214: on ADNI, does the per-box InfoNCE code read the deep grey own part when each box's T1 is paired with a second, separately augmented copy of the same T1 instead of with FLAIR? (training: three GPU jobs, then one CPU job; rules written 15 Dec 06:57, before any of its code and before any result; the user said "Ok let's do that" to "a per-box code trained on T1 alone, from two augmented copies of the same scan")

- **Why.**
  - Stage 213's per-box code paired each box's T1 with the same person's FLAIR. Against the boxes' T1 components it
    read MTL .081–.086 (components .094), DGM .057–.072 (.136) and VENT .21 (.17).
  - The explanation offered after that result, untested: InfoNCE keeps what both views show, and deep grey's
    grey–white contrast is weak on FLAIR.
  - This stage changes only the partner, to a second copy of the same T1 box. If the explanation holds, deep grey
    comes back.
  - Plain alternatives, named before any result: the code (32 units, InfoNCE's spreading of codes over the batch) or
    the small training set (1,121 subjects) loses deep grey whatever the partner. Then DGM stays low here too.
- **The code:** stage 213's in every respect except these.
  - **Both views are the box's T1 window**, and one CNN serves both (the same layers as stage 213's T1 trunk), with
    stage 213's head and box embedding.
  - **Each view is augmented on its own:**
    - shifted by up to 3 voxels per axis (as in stage 213);
    - its values inside the box multiplied by 1 + N(0, 0.1²) and moved by N(0, 0.1²), the same draw for the whole
      window;
    - independent Gaussian noise N(0, 0.1²) added to every voxel inside the box.
    - Voxels outside the box stay 0, and the mask channel is unchanged. The bank's T1 is z-scored inside the brain,
      so 0.1 is a tenth of the brain's spread.
    - Without the noise and intensity changes, two copies of one scan could be matched on their exact voxel values.
  - **Export:** every bank subject's 256 T1 codes, unshifted and not augmented. They stay on the cluster.
  - Seeds 42, 1 and 2; each run's network before training is kept as its random-weight twin.
- **Readout:** stage 212's and 213's, exactly (the fast readout, stage 156's subjects and own parts, five folds, the
  box chosen on training folds among the 256).
- **Toy check, before anything runs on ADNI:** a toy bank whose boxes each hold two latents, one drawn in both scans
  and one drawn only in T1.
  - Stage 213's T1–FLAIR trainer and this stage's T1–T1 trainer are each trained on it.
  - The check passes when the T1–T1 code reads the T1-only latent (held-out R² at least .5 in every box) and the
    T1–FLAIR code reads it at most .3 in every box, while both read the shared latent (at least .5).
  - If it fails, the stage returns to the user before any job.
- **Checks (the scoring stops if any fails):**
  - stage 156's subjects and targets rebuild exactly;
  - the boxes' T1 components reproduce stage 212's GEO256 reads within .002;
  - this stage's exports and stage 213's trained exports hold every bank subject, and every code is finite;
  - in every seed, the T1–T1 code's chosen read of VENT's raw measures is at least .30.
- **Rules** (own parts; the box chosen on training folds; 95% intervals from 1,000 paired subject resamples):
  - **R214a, against the box's T1 components (as R213), for MTL and DGM:** a seed beats when it reads at least .02
    more with the interval above zero, and is worse when it reads at least .02 less with the interval below zero.
    The verdict per group: "more" (2 or 3 seeds beat), "less" (2 or 3 worse), otherwise "no different".
  - **R214b, the explanation, DGM:** the T1–T1 code against stage 213's T1–FLAIR code of the same seed number.
    "The FLAIR pairing explains the deep-grey loss" when 2 or 3 seeds read at least .02 more with the interval above
    zero; otherwise "it does not".
  - Read together: R214b yes with R214a "no different" or "more" means the partner explains the whole loss. R214b yes
    with R214a "less" means it explains part of it.
- **Noise, before the rules:** as stage 213. Paired intervals at n = 1,019 are about ±.016 to ±.02 wide (stage 213:
  ±.018 to ±.024), and all codes are chosen the same way.
- **Described:**
  - MTL and VENT in R214b's comparison;
  - the random-weight twins;
  - the acquisition read at the chosen boxes, since two copies of one scan share its scanner completely;
  - each run's loss and top-1 curves, training batch against the val split;
  - which box each fold chose.
- **What follows.**
  - **R214b yes:** the pairing partner decides which anatomy the code keeps, shown structure by structure on real
    anatomy. That is the paper's diagnosis in its plainest form. If R214a is also "no different" or "more", the T1–T1
    code is a label-free learned regional code at the components' level.
  - **R214b no:** the explanation is wrong. The per-box InfoNCE code loses deep grey whatever its partner, and the
    boxes' T1 components stay the bar.
- **Run.** Three Run:ai GPU jobs (any GPU, about an hour each), then one CPU scoring job submitted by the watcher, all
  with the user's OK. Only `score.json`, `rules.txt` and the logs come back, each checked for a subject ID.

#### Toy check failed (15 Dec 07:00, before any job; the stage returns to the user, as the rules say)

- `test_box_t1t1.log`: `augment` keeps the mask and the zeros outside the box, with the rules' spreads (noise .099);
  a step in 1, 2 or 4 parts gives the same gradient (relative difference 9e-7). Then the toy check, 800 steps per
  trainer, held-out R² per box:

  | Code | shared latent (both scans) | T1-only latent |
  |---|---|---|
  | T1–T1 (this stage) | .83–.90 | .67–.94 |
  | T1–FLAIR (stage 213's trainer) | .88–.99 | **.42–.71** (rule: at most .3) |
  | random weights | .12–.44 | .66–.80 |

- **It fails on the T1–FLAIR side.** Training on T1–FLAIR moved the code toward the shared latent (.12–.44 to
  .88–.99) and away from the T1-only one (.66–.80 to .42–.71), but did not remove it. The theory's drop is the limit
  of training; at this length it is partial. The T1–T1 code keeps both, as the rules expected.
- Nothing has been submitted.

#### Amendment A1 (15 Dec 07:10, before any job and any ADNI result): the stage runs although the toy check failed

- The user, shown the failed check and told the toy's T1–FLAIR run was far from trained (loss still falling fast at
  step 800, held-out top-1 .36 against .87 for T1–T1), said "Let's run the t1-t1 run".
- The toy check is therefore described, not a gate. What it shows: pairing with FLAIR lowered the T1-only latent's
  read (.66–.80 random, .42–.71 trained), while the T1–T1 code kept it. R214b measures that same difference on ADNI.
- *The sentence "If it fails, the stage returns to the user before any job" has been followed; the user chose to go
  on.* Nothing else changes: 20,000 steps, so the comparison with stage 213's 20,000-step codes is like for like.

#### Stage 214 built, tested and submitted (15 Dec 07:22, this session)

- **Files:** `box_t1t1.py` (a5de66af979a; imports stage 213's `box_infonce.py` unchanged), `score_codes.py`
  (e317ebe118d9; shared with stage 215), their tests, `job_train214.sh`, `job_score214.sh`, `submit_s214.sh`,
  `wait_s214.sh` (made from stage 213's).
- **`test_box_t1t1.log` passes:** augmentation (mask kept, zeros outside the box, the rules' spreads); a step in parts
  gives the same gradient; the toy (described since A1): T1–T1 keeps both latents (T1-only .67–.94), T1–FLAIR lowers
  the T1-only latent to .41–.70.
- **`test_score_codes.log` passes:** the verdicts on either side of .02; end to end for stages 214 and 215 on stage
  213's stand-ins (the bar recomputes exactly); four checks bite.
- The read-only checks passed; code copied with checksums; no ADNI data moved. **Submitted 07:22** on the user's
  instruction ("Let's run the t1-t1 run") as `burden-s214-s42`, `-s1`, `-s2` (one GPU each). `wait_s214.sh` submits
  `burden-s214-score` (CPU) once all three are DONE.

#### Stage 214 read (15 Dec 08:55; trained 07:22–08:25, scored about 08:30–08:55)

- **Checks passed:** subjects rebuilt; the bar recomputes stage 212's reads exactly; nine code sets complete and finite;
  VENT raw .60–.62 (need .30); no subject ID in `score.json`, `rules.txt` or the logs.
- **R214a: MTL less; DGM less. R214b: it does not.** Own parts, the box chosen on training folds:

  | Code | VENT | MTL | DGM |
  |---|---|---|---|
  | T1 components (bar) | .168 | .094 | .136 |
  | T1–T1 code (this stage) | .167–.169 | .017–.030 | .032–.056 |
  | its random-weight twin | .107–.129 | .022–.030 | .045–.075 |
  | T1–FLAIR code (stage 213) | .205–.210 | .081–.086 | .057–.072 |

  - Against stage 213's T1–FLAIR code: DGM −.016, −.018, −.025 (one interval below zero); MTL −.05 to −.07; VENT −.04.
  - Against its own twin, training added VENT (+.04 to +.06) and nothing for MTL or DGM.
- **The matching task was solved outright:** top-1 1.00 on the val split and on training subjects by step 20,000
  (val loss .09). Two copies of one scan can be told from 63 others by details that do not track the measures.
- **Reading:** the explanation offered after stage 213 (FLAIR drops deep grey) is not supported. Pairing a box with a
  copy of itself reads less of every structure than pairing it with FLAIR. The FLAIR pairing makes the task hard enough
  that the code must keep anatomy; it does not explain the deep-grey shortfall. That shortfall against the components
  stays unexplained.
- **What follows (the rules):** R214b "no": the per-box InfoNCE code loses deep grey whatever its partner, and the
  boxes' T1 components stay the bar.
- *Clarified 15 Dec 09:16:* the T1–T1 code failed for its own reason (the task was too easy, top-1 1.00), so this stage does not
  support stage 213's FLAIR explanation but cannot rule it out either. "It does not explain the deep-grey shortfall"
  above means only that R214b's test came out "no".
