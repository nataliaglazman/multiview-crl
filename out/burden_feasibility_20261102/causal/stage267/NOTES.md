### Stage 267: what drives E512's memorisation? Four levers, each one change from E512 (training; claimed 19 Dec 08:51, rules written 19 Dec about 09:10, before this stage's code or any of its runs; desktop session 2861382a; the user's words: "can you create tests for all of these to see their effects of memorisation", on a list of four levers, quoted below)

- **Why.**
  - E512 is the contrastive model adopted after stage 260 part S: the recipe's InfoNCE on the autoencoder's encoder
    (`train_ae.py`'s four stride-2 convolutions, flatten, one linear map to 512 units), trained on C's pipeline (stage
    251). It agrees across seeds (top-20 a .917) and reads held-out anatomy (M .228 whole, .187 own parts).
  - It memorises. Memorisation is stage 188's measure. The **own part** of a seed's code is the part the other seeds'
    codes do not predict. Among training people a person's T1 and FLAIR own parts agree (.55–.56); among new people
    they hardly do (.07–.11). The **drop** (training agreement minus new agreement) is .467, .490 and .439 for seeds 42,
    1 and 2. The noise level for a drop, d*, is .027 (stage 188's simulation).
  - Stage 266: stronger augmentation shrinks the drop (moderate .27–.28, strong .13–.17) but leaves every seed
    memorised.
  - The user's list, verbatim:
    1. "A negative-free objective such as VICReg on E512. This would test whether explicitly pushing different subjects
       apart is driving memorisation."
    2. "Early stopping using validation loss. Evaluate checkpoints every 1,000 steps, particularly before 10,000."
    3. "Shared encoder weights across modalities. Test whether limiting the ability to learn two independent
       subject-specific mappings improves generalisation."
    4. "Remove the residual input channel in a controlled E512 experiment. It may amplify individual deviations that
       make subjects identifiable."
  - What each lever changes:
    1. The InfoNCE pushes each training person's code away from the 31 other people in its batch, who under code
       batches are that person's nearest neighbours in the code. VICReg has no negatives: it pulls the two views'
       codes together and keeps every unit spread out and the units uncorrelated within the batch.
    2. E512's validation loss is lowest at 2,000–6,000 steps and rises to step 20,000 (below), while the drop grows from
       step 10,000 (.34–.39) to step 20,000 (stage 266). Stopping where the validation loss is lowest may stop before
       memorisation grows.
    3. E512 trains two networks, one per view, both starting from the same weights. One network for both views cannot
       keep two separate mappings in two sets of weights.
    4. E512's input has two channels: the scan and its **normative residual** (the scan minus the training mean and its
       projection on the 16 largest training PCA directions, scaled, 0 outside the population mask). The residual
       shows each person's deviations directly.
- **Known before these rules:** every result in HANDOFF and the stage notes by 19 Dec 08:50 (stages 188, 251, 260,
  265 and 266 included), and E512's logged validation curve, fetched from the cluster's training logs at 08:53
  (aggregates only). Nothing of this stage.

  | E512's held-out InfoNCE on the 275 validation people | 0 | 2,000 | 4,000 | 6,000 | 8,000 | 10,000 | 14,000 | 20,000 |
  |---|---|---|---|---|---|---|---|---|
  | seed 42 | 1.774 | .095 | **.086** | .132 | .096 | .104 | .131 | .178 |
  | seed 1 | 1.908 | **.084** | .085 | .089 | .093 | .098 | .130 | .190 |
  | seed 2 | 1.722 | .090 | .082 | **.079** | .088 | .096 | .129 | .175 |

  Over the same steps the code's effective rank on validation people rises from 29–30 (step 2,000) to 54–57 (step
  20,000), and validation top-1 stays at .99–1.00 from step 2,000. E512's runs kept a checkpoint every 2,000 steps.

#### Arms

- **Each arm is E512's job with one change.** E512's job is stage 251's: stage 228's trainer copy, `cold 20000 2000`,
  `--pool tail --t1key t1 --real --residual --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
  --predict-weight 0 --content-units 512 --code-batches 500 --code-neighbours 31 --keep-checkpoints --backbone ae`:
  two input channels, code batches (an anchor and its 31 nearest people in the arm's own code, rebuilt every 500
  steps), each view moved on its own by up to 3 voxels and 3° per axis, AdamW at 1e-4 with the recipe's clip (2.0),
  batches of 32 people, no prediction term. Seeds 42, 1, 2; 20,000 steps; V100-32GB.

  | arm | the one change |
  |---|---|
  | **V** (VICReg) | the training loss is VICReg in place of the InfoNCE |
  | **K** (early stopping) | an evaluation and a kept checkpoint every 1,000 steps (E512: 2,000); every checkpoint exported; the code read at the checkpoint with the lowest validation loss |
  | **W** (shared encoder) | one network codes both views |
  | **R** (scan only) | the residual channel removed from the input |

- **V.** VICReg as Bardes, Ponce and LeCun (ICLR 2022) give it (their Algorithm 1 and released code), on the two views'
  512-unit codes z₁, z₂ of a batch of 32 people:
  - invariance: the mean squared difference between z₁ and z₂, weight 25;
  - variance: per view, the mean over units of max(0, 1 − √(var + 10⁻⁴)), var over the batch (n − 1); the two views
    averaged; weight 25;
  - covariance: per view, the sum of the squared off-diagonal entries of the batch covariance matrix (codes centred,
    divided by n − 1), divided by the number of units; the two views summed; weight 1.
  - On the code as the encoder outputs it: no per-batch standardisation and no expander head. The batches are E512's
    code batches, the neighbours read on the arm's own code as E512's are. The InfoNCE of each training batch is still
    computed, without gradient, and logged (gate L), and the evaluations are unchanged (their held-out loss is the
    InfoNCE), so every arm logs the same measures.
- **K.** E512's job unchanged except `EVERY` 1,000 in place of 2,000. The evaluations read no random stream that
  training uses (the copy check confirms it on the stand-in bank), so K is E512's run again with more checkpoints, up
  to the GPU's non-determinism. Every checkpoint from 1,000 to 20,000 is exported on clean scans with stage 228's
  export.
  - **The stopping point** of a seed: among its checkpoints 1,000 to 20,000, the one with the lowest held-out loss in
    its evaluation, the earlier one on a tie. The held-out loss is the trainer's: the training InfoNCE on consecutive
    batches of 32 of the 275 validation people's clean codes. The pick uses no test person and no label.
  - **K_stop** is each seed's code at its stopping point; **K20** is its code at step 20,000. K is read against K20, the
    same run (paired), not against E512.
- **W.** The FLAIR network is the T1 network: one module, so the same weights at every step, and each step's gradient
  is the sum of both views'. E512's two networks start from the same weights, so W starts where E512 starts. Nothing
  tells the network which view it reads; it sees the contrast.
- **R.** The input is the scan alone. The network starts from E512's untrained weights (the same seed's draw) with the
  residual channel's weights removed from the first convolution, so at step 0 it is E512's untrained network with the
  residual input set to zero. The residual is read nowhere: training, code-batch rebuilds, evaluations and the export.
- **Runs:** `adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_{vicreg,ckpt1k,shared,scanonly}_s{seed}`. V, W and R also
  export their step-10,000 checkpoint (described), as stage 266 did.

#### Readings (stage 266's, unchanged)

- **References:** E512 (stage 251's exports, seeds 42, 1, 2) for V, W and R; K20 for K_stop.
- **Memorisation:** stage 188's measure as stages 260 S and 266 read it: stage 222's copy of `memorisation.py`
  (ae0cecd5ed06) unchanged, each 512-unit code entering as its top 20 principal components fitted on the training
  people, so that d* = .027 applies; each seed's own part against the other seeds of its own arm (K_stop: the other
  seeds' stopping points). 1,121 training people; 431 new (275 validation and 156 test).
- **Seed agreement a:** stage 260 S's top-20 a (stage 222's copy of `seed_stability.py`, daf32adad324): each seed's
  whole code predicts each other seed's top 20 components, K′ over five folds of all 1,552 people, views averaged, the
  median over the six ordered pairs; intervals from 1,000 shared subject resamples.
- **Anatomy M:** stage 187's FreeSurfer readout through stage 251's `anatomy()`: the seeds' median view-averaged kernel
  R², averaged over the measures the image reads (192 of the whole table; 37 own parts), on the 272 held-out people;
  intervals from stage 181's shared subject resamples.

#### Rules, for each arm against its reference (E512 for V, W, R; K20 for K)

- **Rule M (stage 188's words, the arm alone):** **not memorised:** in every seed d < d* (.027); **memorised:** in
  every seed d ≥ d* and the memorised share (1 − new agreement / training agreement) ≥ .5; **partly:** anything else.
- **Rule B (how much less):** Δ_B = the reference's median drop − the arm's median drop; margin .08 (stage 188's
  simulation). **less memorisation:** Δ_B ≥ .08; **no difference:** |Δ_B| < .08; **more memorisation:** Δ_B ≤ −.08.
- **Rule A (anatomy), each table (whole, own), held out:** Δ_A = M(arm) − M(reference), paired resamples; stage 187's
  margins. **costs anatomy:** Δ_A ≤ −.03, interval below 0; **gains anatomy:** Δ_A ≥ .03, interval above 0; **level:**
  |Δ_A| ≤ .01, interval inside ±.03; **unresolved:** anything else.
- **Rule S (seed agreement):** D = a(arm) − a(reference); margin .03 (stage 184's null at n = 1,552, three seeds per
  arm). **agrees less:** D ≤ −.03, interval below 0; **agrees more:** D ≥ .03, interval above 0; **no different:**
  |D| < .03; **unresolved:** anything else.
- **Reading per arm (stage 266's, the user's "Below noise, no cost"):**
  - **sufficient:** "not memorised"; rule A not "costs anatomy" on either table; rule S not "agrees less"; and no
    unresolved cost whose point is at or below −.03;
  - **prevents memorisation, at a cost:** "not memorised" with a cost word (named);
  - **prevents memorisation, cost unresolved:** "not memorised", no cost word, an unresolved cost at or below −.03;
  - **reduces it, not enough:** not "not memorised", rule B "less memorisation" (its costs named);
  - **no help:** rule B "no difference" or "more memorisation" (rule B's word is given).
- **K only:** if every read seed stops at step 20,000, K reads **does not stop early** and its rules are not read.
- **The answer for each lever** (the reading, then):
  1. V "sufficient" or "prevents …": **pushing people apart drives the memorisation**; "reduces it, not enough": **it
     drives part of it**; "no help" with rule B "no difference": **it is not what drives it**; "no help" with rule B
     "more memorisation": **the negative-free objective memorises more**.
  2. K: **early stopping** is sufficient / prevents it at a cost / reduces it, not enough / is no help, by K's reading.
  3. W: **sharing the encoder** …, by W's reading, in the same words.
  4. R: **removing the residual** …, by R's reading, in the same words.
  Costs are named with each.

#### Gates (if R or T fails, nothing is read; if L fails for a seed, that seed is dropped and gate T reapplied)

- **R_M, R_S, R_A (stage 266's):** E512's own-part drops recomputed in this job equal stage 260 S's (.466824, .489592,
  .439119), its median top-20 a equals .917144, its held-out M equals stage 251's (.227639 whole, .187444 own), each
  within .002.
- **A (stage 188's):** ae512's own part (stage 175) drops by d* or more in at most one seed; otherwise rule M reads
  "unresolved".
- **T:** at least two seeds per arm trained to step 20,000 and exported, every export holding E512's people in E512's
  order. For K, a seed counts only if its validation curve has all 21 evaluations (0 to 20,000) and all 20 checkpoints
  are exported. With two seeds, the reading says so.
- **L (trained):** for every seed, the training InfoNCE's 50-step average at step 20,000 is at most half its step-50
  value (stage 222's L1). For V it is the logged InfoNCE (computed without gradient): VICReg's own loss need not halve
  (its covariance term has a floor in batches of 32, below).
- **P (K's pick):** the stopping points the cluster scored are the ones the rule gives from the logged validation
  curves, re-derived on the PC.

#### Plain explanations, named before the results

- **The code is simply fitted less** (any arm). A weaker code memorises less for that reason alone. Rule A reads the
  anatomy and rule S the agreement. Described: each code's participation ratio; each run's training InfoNCE and top-1
  among training and new people.
- **V.**
  - **Spread within code batches still separates neighbours.** VICReg's variance term asks every unit to spread the 32
    people of a batch, who are nearest neighbours in the code. That separates close people, unit by unit if not pair
    by pair. If V memorises as much, negatives are not shown to be the cause, but neighbour batches remain a
    candidate. Described: the batches' anatomy spread at each rebuild (the trainer's log).
  - **A flat spectrum.** VICReg pushes every unit to the same spread and decorrelates them, so the code's top 20
    components, on which the memorisation measure reads, are less defined. Described: participation ratio; the drops
    of the whole code and the shared part.
  - **A floor on the covariance term.** In a batch of 32 the 512 × 512 covariance has rank at most 31, so its
    off-diagonal entries cannot all be 0; VICReg settles with units spread below 1 (about .6 if all are equal).
    Official VICReg has 8192 units in batches of 256–2,048 (4–32 units per person in the batch; here 16).
- **K.**
  - **Stopping early is less training.** The early code is narrower (rank 29–35 at 2,000–6,000 steps against 54–57 at
    20,000) and may read less anatomy. Rule A.
  - **The validation loss reads only cross-view matching** among validation people in batches of 32, not anatomy.
  - **The pick uses the validation people,** who are 275 of the 431 new people in the memorisation measure and part of
    the 272 held-out people in M. Described: K_stop's and K20's drops on the 156 test people alone (no d* at that n).
  - **A re-run.** K20 against E512 is described (drops, M, a).
- **W.**
  - **Half the weights:** one network of 7.5 million parameters in place of two (the linear map is 7.1 million of
    each). A smaller model may memorise less for that reason.
  - **One network can still learn two mappings:** it sees which contrast it reads.
- **R.**
  - **The residual adds no information:** it is a fixed linear function of the scan, which the network could compute.
    Removing it changes what is easy to learn, not what is there.
  - **Anatomy may drop:** on the synthetic bank the residual was needed (frozen recipe, items 41–44).
- **Seed noise:** three seeds per arm; the margins and d* come from simulations at this n (stages 184 and 188).
- **The GPU:** every arm trains on V100-32GB, as E512 did. A job on another GPU is described and enters no rule.

#### Described (no rule)

- Every seed's own-part training and new agreement, drop and memorised share; the whole code's and shared part's
  drops; the cross-seed share.
- **K's trajectory**, at every 1,000 steps from 1,000 to 20,000: each seed's drop and the step's rule M word, held-out
  M on both tables, a; the validation curve; each seed's stopping point; the earliest step, if any, at which every
  seed's drop is under d*, with its M.
- K20 against E512; V, W and R at step 10,000 (drop and held-out M).
- Cross-arm agreement: E512's seeds predict each arm's top 20, and each arm's E512's.
- M on all 982 people with FreeSurfer anchors, both tables, every code.
- Each run's step-20,000 log lines (training InfoNCE; V: VICReg and its three terms; held-out InfoNCE; top-1 among
  training and new people) and its GPU.

#### Expectation (before results, low confidence)

- **V: no help** (median drop .40–.50). VICReg pays for every unit of 512 to spread across 1,121 training people and to
  agree across the views, which identity details can do as well as anatomy. Anatomy level or a cost; agreement no
  different or less.
- **K: reduces it, not enough.** Stopping points at 2,000–6,000 steps; median drop about .20–.30 against K20's
  .44–.49; anatomy level or unresolved; agreement no different.
- **W: no help** (median drop .40–.50).
- **R: no help, or reduces it, not enough** (median drop .35–.45); anatomy unresolved.
- So no lever is sufficient alone, and early stopping does most.

#### To build (as written before the build)

- `warm.py`: a copy of stage 228's trainer (9a37181e57fe) with three flags, all off by default: `--vicreg` (V),
  `--shared-encoder` (W) and `--cut-residual` (R: E512's two-channel start cut to the scan channel; needs no
  `--residual`). Each needs `--backbone ae`. With all three off it trains exactly as stage 228's copy does. K needs no
  flag (`EVERY` 1,000).
- `vicreg267.py` (the loss) and `test_vicreg267.py`: the three terms against a direct NumPy computation; the
  coefficients; a collapsed code pays the full variance term; the floor of the covariance term at batch 32.
- `check_copy267.py`, on the synthetic stand-in bank (stage 251's), CPU:
  - flags off, E512's flags: the copy's weights after some steps equal stage 228's copy's bitwise;
  - evaluating every step in place of only at the end changes no weight (K);
  - V trains, logs the InfoNCE and VICReg's terms, and its gradient is VICReg's alone;
  - W: the two views' networks are one module (the same tensors) at every step; the export codes both views with the
    trained weights;
  - R: the step-0 network equals E512's untrained network with the residual channel cut, every other weight equal,
    and with the residual set to zero it gives E512's untrained codes; the export reads the scan alone;
  - every arm exports, finite 512-unit codes equal to the trained encoders' on clean scans, IDs in order.
- `score267.py` (cluster scoring and PC rules; stage 266's measures and words, this stage's arms) and
  `test_score267.py`.
- `job_train.sh` (arms V, K, W, R), `job_s267_score.sh`, `submit_s267.sh`, `wait_s267.sh`, adapted from stage 266's.
  V100 jobs ask for 8 CPU cores.
- **Checked before submission:** the tests; the copy check; a dry run of the submission.

#### Runs as

- Twelve V100-32GB training jobs (about 10–13 hours each; K's 20 exports add some), then one CPU scoring job. Only
  aggregates come back. Each submission needs the user's OK.

#### Built (19 Dec, 09:24; nothing submitted)

- **Files** (sha256, first 12 characters): `warm.py` cee2a4d38d02 (stage 228's copy plus the three flags; `diff` against
  stage 228's shows only them), `vicreg267.py` db2cf518f12b, `job_train.sh` aa4b05b6f581 (refuses any other
  `warm.py` or `vicreg267.py`), `job_s267_score.sh` 865699ba97f4, `score267.py` 5ffea4586ebd, `submit_s267.sh`
  b90d39173acf, `wait_s267.sh` f90e19de2a5a, `check_copy267.py` e08bf1d794ed, `test_score267.py` 1001990591d7,
  `test_vicreg267.py` ff63c16f7cee.
- **Tests: 31 pass.** 9 for the VICReg loss. 22 for the scorer: the rule words; the stopping rule (step 0 never
  picked, the earlier step on a tie); gate L, with V read on its logged InfoNCE; gate P; the paths against stages 251
  and 260 and the job script; and end to end on stand-in exports and curves (the cluster's `score()` with a stand-in
  anatomy block, then the rules at the stand-in's own gates, gate T with one seed, a wrong pick, a K that never stops
  early).
- **Copy check** (`check_copy267.txt`: CHECK COPY 267 PASSES; synthetic stand-in bank, 64 training rows, 6 steps,
  V 50):
  - K's flags (E512's) on this copy against E512's flags on stage 228's copy: largest weight difference 0. The report
    history is equal except effective rank, which moved in its last float32 bit (2.2 × 10⁻⁷ relative; a threaded
    eigen-solve, not training). The first try compared everything exactly and failed on that field alone; the check
    now compares effective rank within 10⁻⁵ and everything else exactly.
  - K: evaluating and checkpointing at every step leaves the same weights (difference 0); the curve script writes
    every evaluation.
  - V: VICReg with gradient at 50 of 50 steps; the InfoNCE never with gradient (53 times without); stage 251's parser
    reads the 50-step line; step 0 is E512's; the weights move.
  - W: both views' networks hold the same tensors at every checkpoint.
  - R: the start is E512's untrained network with the residual channel's weights cut (codes difference 0 against
    E512's with the residual set to zero); the global random state is unmoved; batches carry one channel.
  - Every export (V, K, W, R finals and K's checkpoints) equals the trained encoders on clean scans (difference 0),
    IDs in order.
- **Dry run** (`DRY=1 bash submit_s267.sh`, 09:22): every check passes (tests; checksums; the cluster's stage 228
  trainer and export, `adni_width.py`, the measures, `code_audit.py`, `stage187/`; the inputs; no stage 267 run or
  job). It would copy five files to the cluster's `stage267/` and submit `burden-s267-{v,k,w,r}-s{42,1,2}` (V100,
  8 cores each), then start `wait_s267.sh`.
- **Three choices made in the build, not in the rules above:**
  - the watcher scores if any arm has two seeds done, since gate T is read per arm (stage 266's stopped if either arm
    had fewer);
  - gate R_S reads E512's a from the first cell present among V, W, R and K20 against E512;
  - the watcher also copies back each run's training log (checked for subject IDs), for the rebuild spreads described
    above.

#### Submitted (19 Dec 09:36–09:38)

- The user: "Submit it". The first try (09:33) stopped at the Run:ai check before copying anything: the head node's
  login had expired. The user logged in again ("Logged in"), and `submit_s267.sh` re-ran every check, copied
  `warm.py`, `vicreg267.py`, `job_train.sh`, `job_s267_score.sh` and `score267.py` into the cluster's `stage267/`
  (checksums checked) and submitted `burden-s267-{v,k,w,r}-s{42,1,2}` (V100, 8 cores each).
- `wait_s267.sh` (PID 3265704 in `wait.pid`, log `wait.log`) watches the twelve jobs, submits `burden-s267-score`
  when they end, copies back the aggregates and writes `rules.txt` and `rules.json` here.
- **First check (09:41):** all twelve started at 09:37–09:38 on V100-SXM2-32GB with `warm.py` cee2a4d38d02, each
  arm's marker line in its log. K's step-0 evaluation and step-50 training InfoNCE equal E512's to the printed digits
  in all three seeds (1.801, 2.494, 1.809), so K is E512's run again so far; W's step-0 evaluation equals E512's (the
  same start). R runs at about .9 s/step against 2.2–2.3 for the others (one input channel to move and jitter). V's
  logged InfoNCE at step 50 is 7.7–13.3 (E512's 1.8–2.5); its VICReg loss is 23.5–23.6 (variance term .87–.90).
- **Watcher restarted (13:05).** The first watcher (PID 3265704) marked 11 of the 12 jobs failed between 09:44 and
  09:55: Run:ai's describe reported Phase "Failed" while each job's one pod kept training (Running Pods 1/1, no failure
  event; all twelve still train, none restarted). With 11 marked failed it would not have scored. `wait_s267.sh` now
  reads a job as running whenever a pod of it runs, and wants a terminal phase three polls in a row (tested on running,
  missing and completed jobs). The new watcher (PID 3335909; the first one's log kept as `wait_first.log`) sees all
  twelve running; at 13:06 V was at steps 8,000 / 7,450 / 7,600, K 7,200 / 7,150 / 7,750, W 8,500 / 8,000 / 8,500 and
  R 14,850 / 15,800 / 14,800 (seeds 42 / 1 / 2).

#### Results (read 19 Dec 22:07; `rules.txt`, `rules.json`, `score.json`)

- **Runs:** all twelve trained 09:37–20:40 on V100-SXM2-32GB, one pod each, no restarts (the first watcher's false
  "failed" marks are above). Scored 20:42–22:06 (`burden-s267-score`); no file held a subject ID.
- **Gates: all pass.** L: every seed's training InfoNCE fell to .003–.006 (V's logged one from 7.7–13.3). P: the
  stopping points the cluster scored (5,000 / 2,000 / 5,000 for seeds 42 / 1 / 2) are the rule's, re-derived on the PC
  from the curve files; the log's losses agree. T: three seeds in every arm. R_M, R_S and R_A exact (E512's drops
  .466824 / .489592 / .439119, a .917144, held-out M .227639 / .187444). A: ae512's drops .017 / .008 / .006.
- **V (VICReg): no help. Pushing people apart is not what drives it.** Rule M memorised (drops .432 / .387 / .436,
  shares .83–.94); rule B no difference (Δ_B = .467 − .432 = +.035); rule A costs anatomy on both tables (held out
  −.114 [−.125, −.096] whole, −.109 [−.128, −.088] own; M .114 / .078); rule S agrees less (a .667 against .917, D
  −.250 [−.258, −.246]). Its code is flat: participation ratio 242–285 against E512's 74–81.
- **K (early stopping): reduces it, not enough.** Stopping points 5,000 / 2,000 / 5,000. Rule M partly (drops .206 /
  .093 / .229; seed 1's memorised share .37); rule B less memorisation (Δ_B = .384 − .206 = +.179, against the same
  runs at step 20,000); rule A level on both tables (+.010 [−.000, +.017] whole, +.004 [−.008, +.013] own); rule S
  agrees more (a .951 against .900, D +.051 [+.046, +.056]).
- **W (shared encoder): no help.** Rule M memorised (.411 / .472 / .426); rule B no difference (Δ_B +.041); rule A
  level (−.007 [−.014, +.001], −.004 [−.014, +.007]); rule S no different (a .889 against .917, D −.029).
- **R (scan only): reduces it, not enough.** Rule M memorised (.274 / .310 / .305, shares .69–.73); rule B less
  memorisation (Δ_B +.162); rule A gains anatomy on both tables (+.049 [+.036, +.062] whole, +.043 [+.016, +.067]
  own; M .276 / .231); rule S agrees more (a .966 against .917, D +.048 [+.047, +.053]).
- **Answers:** pushing people apart is not what drives it (costs: anatomy on both tables, seed agreement); early
  stopping reduces it, not enough; sharing the encoder is no help; removing the residual reduces it, not enough. No
  lever is sufficient alone.
- **Against the expectation:** as expected for V, K and W (K's drop .206, inside the expected .20–.30; its stopping
  points inside 2,000–6,000). R did better than expected: drop .305 (expected .35–.45), and it gains anatomy
  (expected unresolved).

Described (no rule):

- **K's trajectory:** the median drop is .078 at 1,000 steps, .14–.23 at 2,000–6,000, .31–.36 at 7,000–11,000 and
  .30–.44 after. Rule M reads "partly" at 1,000 and 2,000 steps and "memorised" from 3,000 on; no step has every seed
  under d* (at 1,000 steps the drops are .065–.102). Held-out M peaks at 3,000–6,000 steps (whole .243–.244, own
  .189–.192) and eases to .231 / .186 at 20,000; a falls steadily from .973 to .900; the participation ratio rises
  from 31 to 66–82.
- **Test people alone (156; no d* at that n):** K_stop .263 / .128 / .235 against K20 .393 / .334 / .428 (E512 .473 /
  .481 / .462): the same gap as with all 431 new people, so the pick's use of validation people does not make it.
- **The rerun (K20 against E512):** drops .384 / .303 / .404 against .467 / .490 / .439, medians .384 against .467: a
  gap of .083, the size of rule B's margin, from GPU non-determinism alone (the two runs agree to the printed digits
  at step 50). a .900 against .917; M +.004 / −.001. Neighbouring K checkpoints swing by up to about .1 (16,000 /
  17,000 / 18,000: .416 / .305 / .411). So one run's drop is noisier than rule B's margin allows for: V's and W's "no
  difference" (+.035, +.041) are well inside this noise; R's and K's differences (+.16, +.18) are about twice it.
- **At step 10,000** (median drops): E512 .343, V .369, W .295, R .123. Held-out M against E512's: V −.113 / −.101,
  W −.003 / +.003, R +.042 / +.042.
- **R against stage 251's ae512** (not paired; the same readout and held-out people): R's held-out M .276 whole,
  .231 own against ae512's .240 / .185 and E512's .228 / .187, the highest at 512 units in this study so far, from a
  narrower code (participation ratio 47–49 against 74–81; effective rank 39 against 54–57).
- **Cross-arm agreement (top 20):** E512 → V .574, V → E512 .656; E512 → W .879, W → E512 .872; E512 → R .852,
  R → E512 .767; E512 → K20 .910, K20 → E512 .913.
- **Matching (training logs):** V matches training people perfectly but new people worse as it trains (top-1 on new
  people .867 / .945 / .904 at 20,000; seed 42's held-out loss .55 at 2,000 steps, 2.26 at 20,000). W's and R's
  held-out losses stay low (.073–.084 and .055–.057 at 20,000; R's flat at .05–.06 from 4,000 steps; E512's
  .175–.190). V's VICReg terms at 20,000: variance .435–.439 (unit spread about .56), covariance 3.34–3.38.
