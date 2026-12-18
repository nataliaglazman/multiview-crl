### Stage 251: does the loss or the network carry the wide autoencoder's anatomy lead on ADNI? The InfoNCE (E512) and the reconstruction loss (P512), each on the autoencoder's encoder at 512 units, on C's pipeline (training; rules written 17 Dec about 13:05, before this stage's code exists or any of its runs; the user said "Write the rules" to "Should I write the rules for this matched pair as a new stage?", desktop session 6abc8f08)

- **Why.**
  - At 512 units the 2 mm autoencoder reads FreeSurfer's table better than the contrastive code on the 272 held-out
    subjects (stage 187's M, defined below): whole table .240 against .182 (+.059), own parts .185 against .118
    (+.066). At 20 units it does not: ae20 .180 against C .186, and .087 against .094.
  - The two wide codes differ in much more than the loss:

    | | c512 (stage 150) | ae512 (stage 175) |
    |---|---|---|
    | network | backbone, then TailCode (the whole-map mean and tail means of a 64-channel 24³ map: 448 values, a BatchNorm gauge), then a head 448 → 100 → 512 | four stride-2 convolutions down to 6³, flatten, one linear map 13,824 → 512; one network per view |
    | loss | InfoNCE and the cross-view prediction term | each view rebuilds its own scan |
    | input | the scan and its normative residual | the scan |
    | moves | shifts of 3 voxels, rotations of 3° | none |
    | batches | an anchor and its 31 nearest subjects in code | uniform, 32 |
    | optimizer | AdamW at 1e-4, gradient clip 2.0 | AdamW at 1e-3, no clip |
    | stopping | step 20,000, the last step exported | the best validation epoch (48–72; patience 50) |

  - The paper reads ADNI's comparison as one of objectives (claim A3a: anatomy alike "whatever the objective"; A4:
    the benchmark "does not separate the objectives"). At width the two systems do differ in anatomy, so which
    difference carries the gap decides both how the claim is worded and what to change in the model.
  - Stage 222 swapped one piece each way at 20 units (E: InfoNCE on the autoencoder's encoder; A: reconstruction on
    C's network). Anatomy was described, not ruled: E read the own parts better than CV (+.025 [+.015, +.034]) and the
    whole table worse (−.019 [−.029, −.010]), all subjects. At 20 units the autoencoder has no held-out lead, so those
    swaps cannot say where the wide lead comes from. Stage 228 built the fourth cell at 20 units (the autoencoder's
    encoder and loss on C's pipeline, P); its runs stopped at steps 3,750–7,000 and nothing was read.
  - **Known before these rules:** every result in HANDOFF and the stage notes by 17 Dec 13:00, stages 187, 222 and 228
    included. Nothing of this stage.
- **Arms.** Seeds 42, 1, 2 each; 512 units; a checkpoint every 2,000 steps (`--keep-checkpoints`); the rules read
  step 20,000. Both arms run stage 228's trainer copy (`warm.py` 9a37181e57fe) unchanged.
  - **E512, the InfoNCE on the autoencoder's encoder:** stage 222's E with `--content-units 512`. Each view's encoder
    is `train_ae.py`'s (four stride-2 convolutions with 16, 32, 64 and 64 channels and GELU, flatten, one linear map to
    512 units), both views from the same start. Its outputs are the code: no gauge, no tails, no head. The global
    InfoNCE is the recipe's (each view standardized over the batch, cosine, τ 0.1, cross-view negatives, both
    directions). The prediction term is off: it reads C's map through TailCode's gauge, which this encoder lacks.
  - **P512, the reconstruction loss on the same encoder:** stage 228's P with `--content-units 512`. The same
    encoders, trained only by each view's code rebuilding its clean (unmoved) scan through stage 144's decoder (a
    linear map 512 → 13,824, then four stride-2 transposed convolutions), with stage 120's foreground-weighted squared
    error at weight 1. P512's network is ae512's, with two input channels in place of one.
  - **Both arms keep C's pipeline:** the two input channels, the shifts and rotations, code batches (an anchor and its
    31 nearest subjects in the arm's own code, rebuilt every 500 steps), AdamW at the recipe's 1e-4 with its clip,
    20,000 steps and the last step's export. E512 and P512 differ only in the loss. With the same seed they start from
    the same weights (stage 228's check: P starts from E's untrained network exactly).
  - All six jobs run on V100-32GB, as stages 222 and 228 did. The job logs record each GPU.
  - **Why 512 and not 64:** at 64 units the held-out gap is .021 on both tables (ae64 .221 against c64 .200; .153
    against .132), under the margin.
- **References** (trained, exported and read by stage 187): **c512**, stage 150's 512-unit contrastive runs
  (`adni_n4_96_codebatch_predict1_c512_20k_j3_sS`); **ae512**, stage 175's 512-unit autoencoders (`ae96_u512_sS`).
  Seeds 42, 1, 2 each.
- **Measure.** Stage 187's M, through stage 228's `anatomy()` (stage 187's readout, unchanged) with the codes changed.
  - K′: kernel ridge, cross-fitted over five folds of the 982 subjects with FreeSurfer anchors (710 the encoders
    trained on, 272 held out). Each view's code is read separately and the two views' R² averaged. Per measure, the
    seeds' median. M is the mean over the measures the image reads (R² at least .10 in one view): 192 measures of the
    whole table, and 37 own parts (each measure minus the table's top 5 principal components, fitted on the training
    subjects).
  - The rules read the 272 held-out subjects, whom no encoder trained on. All 982 are described.
  - Intervals: stage 181's subject resamples (seed 181), shared by every code, so differences are paired.
  - **Per seed:** M_s is one seed's view-averaged R², averaged over the same measures, held out.
- **The pieces.** On each table, with M held out:
  - **Δ_net = M(E512) − M(c512):** C's network against the autoencoder's encoder, both trained by InfoNCE on C's
    pipeline.
  - **Δ_loss = M(P512) − M(E512):** reconstruction against InfoNCE, on one network and one pipeline.
  - **Δ_pipe = M(ae512) − M(P512):** the autoencoder's own pipeline against C's, on one network and one loss.
  - The three add up to the gap G = M(ae512) − M(c512) exactly, in the point and in every resample. Stage 187's G is
    +.059 (whole) and +.066 (own).
- **Margins** (stage 187's, from its rules J and L): .03 for a piece that carries; .01, with its interval within
  ±.03, for none.
  - **Noise at this n, from results already read:** stage 187's paired held-out differences have 95% half-widths of
    .011–.023 (B2 − c512 and ae512 − B2, both tables). The 20-unit recipe trained twice with three seeds each (C on
    A100s, CV on V100s) reads held-out M .186 against .183 (whole) and .094 against .093 (own).
  - The subject intervals do not hold seed noise, so a piece that carries also needs its seeds to separate (below).
    With three seeds against three, all of one code above all of the other happens with probability 1/20 when the
    seeds are exchangeable (the exact seed-permutation test). No new simulation is needed.
- **Gates.** If any fails, nothing is read.
  - **R (replica):** c512 and ae512 reproduce stage 187's M within .002. Held out: .181832 and .240432 (whole),
    .118369 and .184586 (own). All subjects: .198875 and .259399 (whole), .157863 and .228235 (own).
  - **T:** at least two seeds per arm trained to step 20,000 and exported, every code with the same subjects in the
    same order. With two seeds in an arm, the seed condition has probability 1/10 under exchangeable seeds, and the
    reading says so.
  - **L (each arm trained):** for every seed, the trained loss's 50-step average at step 20,000 is at most half its
    step-50 value: the training InfoNCE for E512 (stage 222's L1), the training reconstruction for P512 (stage 228's
    L).
- **Rule per piece.** Each of Δ_net, Δ_loss and Δ_pipe, on each table, held out:
  - **Carries:** Δ ≥ .03, its interval above 0, and every seed of the first code above every seed of the second
    (M_s).
  - **None:** |Δ| ≤ .01, with its interval within ±.03.
  - **Reverses:** Δ ≤ −.03, its interval below 0, and every seed of the second code above every seed of the first.
  - **Part:** anything else.
- **Reading (fixed before results).** A piece is named if it carries on both tables. Each named piece is read with its
  consequence:
  - **The network:** InfoNCE on a layout-keeping encoder keeps anatomy that C's network drops at width. The wide
    comparison of stages 175 and 187 compared networks, not only objectives.
    - **Fix:** the autoencoder's encoder becomes the ADNI contrastive encoder at width, once E512's seed agreement and
      memorisation are read (not read here; see Described).
    - **Next:** where C's network drops it, without training: c512's 24³ map averaged to 6³, its 448 pooled values, its
      100 hidden units and its code, each cut to the same number of principal components and read by the same
      readout. The prediction term's share (c512 with `--predict-weight 0`) only if the layers do not settle it.
  - **The loss:** on one network and one pipeline, reconstruction keeps anatomy that InfoNCE drops at width. The
    objective reading of the wide gap stands, now on matched networks.
    - **Fix:** a split code: InfoNCE units for what T1 and FLAIR share, plus units per scan trained to rebuild it.
  - **The pipeline:** C's pipeline costs the autoencoder's own network and loss anatomy at width.
    - **Next:** which part, from stage 228's ablations at 512 units (no moves; no residual channel) and from the kept
      checkpoints (the stopping). The fix is to change that part.
  - **No piece named (the gap is spread):** no single change closes it. ADNI's width comparison is between two
    systems, and the claims are worded that way. For ADNI anatomy in the meantime: ae512. Pieces that carry on one
    table are described with their table.
  - A piece that reverses on both tables is described with what it means. Any other pattern is described.
- **Plain explanations, named before the results.**
  - **Seed noise:** the seed condition and the margins (above).
  - **The GPU:** E512 and P512 train on V100s; c512 and ae512 trained on A100s. Δ_loss compares two V100 arms;
    Δ_net and Δ_pipe cross GPUs. The same recipe on both (CV − C, stage 222) read held-out M −.003 (whole) and −.001
    (own), a tenth of the margin.
  - **The prediction term:** c512 trains with it; E512 cannot (there is no map where TailCode reads one). Δ_net holds
    both the network and the term. Only the next step under "the network" tells them apart.
  - **P512 may generalise worse than ae512 because of C's settings alone:** stage 222's A (the same loss on C's
    network and pipeline, 20 units) fit its training subjects as well as stage 206 did (training reconstruction
    .308–.311) but rebuilt new subjects at .387–.473, against ae20's .288. That is part of Δ_pipe by definition.
    Described: P512's held-out reconstruction at steps 10,000 and 20,000, beside ae512's best validation losses
    (seeds' medians, T1 / FLAIR: .240 / .292).
  - **Training length:** c512 lost anatomy from step 20,000 to step 40,000 (stage 187's B2: held-out whole .182 →
    .158), and the autoencoders stop early. Described: E512 and P512 at step 10,000, and P512 at its kept checkpoint
    with the lowest held-out reconstruction (stage 228's export). That checkpoint is chosen on new subjects who overlap
    the 272, so it is described only.
  - **A layout-keeping encoder may read anatomy untrained:** a random flatten-and-linear map of a 6³ grid keeps much
    of the image. Described: M of each seed's untrained twin (shared by E512 and P512) and of ae512's untrained twin
    (stage 175's `untrained.npz`), beside the image's 64 components (held out: .197 whole, .152 own).
  - **The input:** both arms take the residual channel; ae512 does not. It is part of Δ_pipe.
- **Described:**
  - M on all 982 subjects; every piece and G, on both tables.
  - M_s for every seed of every code, and G's interval.
  - E512 and P512 at step 10,000, P512 at its best checkpoint, and the untrained twins.
  - Each run's step-20,000 log lines: E512's training InfoNCE, top-1 among training and new subjects, and held-out
    InfoNCE; P512's training and held-out reconstruction, and its InfoNCE (logged, not trained).
  - Stage 222's E and A at 20 units beside the pieces, for the trend with width (not matched).
  - Seed agreement and memorisation are not read here: stage 222's measures need all 1,552 subjects and a null
    simulated at 20 units. They are read before any arm is adopted as the ADNI model.
- **Expectation (before results), low confidence:** no piece named (the gap is spread). Roughly, held out:
  - Δ_net about +.01 (whole) and +.03 (own): stage 222's E at 20 units read −.019 and +.025 against CV, all subjects.
  - Δ_pipe about +.03 and +.025: stage 222's A rebuilt new subjects much worse than ae20, and read .039 and .029 less
    held out.
  - Δ_loss the rest, about +.02 and +.01.
- **To build (as written before the build):**
  - `job_train.sh`: stage 228's, with arms E512 (`--backbone ae`) and P512 (`--backbone ae --recon-only`), both with
    `--residual --jitter 3 --rotate 3 --content-units 512`; runs `adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_sS`
    and `..._aerecon_sS`. Exports at step 20,000 and step 10,000, and P512's best held-out reconstruction checkpoint,
    through stage 228's `export228.py` (e39d2e2c8bc3) unchanged. Each seed's untrained twin is exported once
    (`warm.load_ae_run(..., trained=False)`).
  - `score251.py`: stage 228's `anatomy()` with the codes changed, M_s per seed, the pieces, the gates and the rules;
    `test_score251.py`.
  - `submit_s251.sh`, `wait_s251.sh` and `job_s251_score.sh`, adapted from stage 228's.
  - **Checked before submission:** a smoke run of both arms at 512 units on the synthetic stand-in bank (a few steps:
    both train, P512 trains nothing through the InfoNCE, both reload for export with finite 512-unit codes); the
    export path end to end; a dry run of the submission. If the trainer refuses a flag combination these arms need,
    the change is recorded here before any run.
- **Runs as** six V100-32GB jobs side by side (about 8–11 hours each: stage 222's E took about 8 hours on a V100 and
  its A about 10.5), then one CPU scoring job (stage 222's took 13 minutes). Only aggregates come back. Each submission
  needs the user's OK. Stage 228's nine jobs left Run:ai together before step 20,000 with no traceback; if that happens
  here, gate T fails and a rerun needs the user's OK.
- **Built** (17 Dec 14:15, before any run; desktop session 6abc8f08; the user: "Build it"). Files (sha256 prefixes):
  `job_train.sh` 1d688d97787d, `export_twin251.py` a290dc981e6b, `score251.py` ed7f0c2d2c2e, `test_score251.py`
  36dedf812c55, `job_s251_score.sh` 0b82225de7f0, `submit_s251.sh` 814121a057b3, `wait_s251.sh` 6bf369be2e22,
  `check251.py` af8aa467945b, `check_export251.sh` 08ae38c55328.
  - Both arms train with stage 228's trainer copy (`stage228/warm.py` 9a37181e57fe) and export with its `export228.py`
    (e39d2e2c8bc3), unchanged, run in place from the checkout's `stage228/` and checked by checksum in the job and in the
    submission. The trainer accepted every flag both arms need, so nothing changed from the rules. The untrained twin is
    exported by `export_twin251.py`: `adni_width.export` unchanged, with the loader swapped for
    `export228.load(..., trained=False)`.
  - `check251.txt` (CPU; the synthetic stand-in bank, 64 training and 32 validation subjects at 64³; 6 steps per run; the
    job's flags read from `job_train.sh`): both arms train (the encoders move, nothing else in the network does); the
    linear map is 512 × 4,096 and the encoders read two channels; P512 logs a finite held-out reconstruction at each
    evaluation (.09517, .09511, .09504) and E512 has no decoders; P512 starts from E512's untrained network; with the
    InfoNCE scaled by 3, P512 is identical to the last bit while E512 moves (.000974); both reload for export with finite
    512-unit codes equal to the encoders' linear maps. CHECK 251 PASSES.
  - `check_export251.txt` (the job's export steps end to end, 50 steps per arm, the cluster's `adni_width.py`
    04369a9e05ec): the final, step-10,000 and best exports of both arms and E512's twin are finite and 512 wide; the
    twin equals the untrained encoders' codes and P512's starting codes; the best-checkpoint snippet is the job's own,
    cut from `job_train.sh`; finals lines built from the real logs parse for gate L (E512's training line holds
    `global` only, P512's `global` and `recon`). EXPORT PATH PASSES.
  - `test_score251.py`: 20 tests pass: verdict boundaries with the seed condition, the readings, M and the pieces equal
    to stage 228's `arm_stats` on the same stand-in numbers, the pieces adding up to G, gates R, T and L, the trainer's
    log formats, and code paths equal to stage 187's `width.code_paths`.
  - Cluster, read-only (13:40 and the dry run at 14:10): the trainer copy, `export228.py`, root `warm.py`,
    `adni_width.py`, `code_audit.py`, `reference/flags.txt` and stage 187's modules are the expected files; no
    `stage90/warm.py` or `stage228/reference/`; every input is present; nothing of stage 251 exists; Run:ai is logged
    in. `DRY=1 submit_s251.sh` passes every check and prints six submissions with the four A100 nodes and h1–h3
    excluded.
  - Added in the build, no rule changed: the rules print stage 222's E − C and A − C at 20 units and stage 187's
    ae20 − c20 (the "Described" item). Stage 222's A is the reconstruction loss on C's own network, so only its E − C
    is a 20-unit analogue of a piece (Δ_net).
  - Submission needed the user's OK (`submit_s251.sh` from the repo root).
- **Submitted** 17 Dec 14:20 (the user: "Submit them", answering "Submit stage 251's six V100 training jobs to Run:ai?"):
  `burden-s251-{e,p}-s{42,1,2}`, all six running on V100-32GB by 14:21 (the job logs record the GPU). By step 100 every
  run trains at about 1.85 s/step (about 10.5 hours to step 20,000, so done around 01:00–02:00 on 18 Dec). E512's
  training InfoNCE fell from about 1.8–2.5 at step 50 to .25–.28 at step 100. P512's training reconstruction fell
  from .74 to .52–.58. Untrained, the codes already read top-1 .87–.92 among new subjects (logged, not a rule).
  `wait_s251.sh` (PID 2045863, log `causal/stage251/wait.log`) submits `burden-s251-score` when the six are done,
  copies the aggregates back and writes `rules.txt`.

- **Read** (18 Dec 11:43, desktop session 6abc8f08, from the `rules.txt` that `wait_s251.sh` wrote at 00:23 after
  `burden-s251-score`). All three gates pass:
  - R: c512 and ae512 equal stage 187's M to every printed digit.
  - T: three seeds per arm.
  - L: E512's InfoNCE fell from 1.80–2.49 to .004–.005, and P512's reconstruction from .74–.75 to .17.
  - **Reading: THE NETWORK** (held out):
    - Δ_net carries on both tables, with every E512 seed above every c512 seed: whole +.0458 [+.0312, +.0598],
      own +.0691 [+.0516, +.0848].
    - Δ_loss is none on both: whole +.0037 [−.0065, +.0146], own +.0001 [−.0143, +.0117].
    - Δ_pipe is none on both: whole +.0091 [−.0071, +.0232], own −.0030 [−.0132, +.0129].
    - On the autoencoder's encoder, InfoNCE and reconstruction read held-out anatomy alike. The wide comparison of
      stages 175 and 187 compared networks. The expectation (spread) was wrong.
  - **What Δ_net holds.** C's network and C's prediction term (c512 trains with it; E512 cannot).
    - Found on reading, not part of the rule: C's head is 448 → 100 → 512 (`warm.py`, `TailCode.head`, the hidden
      width fixed at 100). c512's code is therefore an affine image of 100 numbers, at most 100 dimensions wide.
    - Stage 187 fits this. Held out, whole: C reads .186, .200, .182 at 20, 64 and 512 units; the autoencoder .180,
      .221, .240.
    - The cap cannot explain the gap at 64 units (+.021 on both tables), which is under it.
  - **Described (no rule):**
    - All 982 subjects: Δ_loss +.021 whole and +.015 own, intervals above 0.
    - Training subjects against held-out ones, whole table: E512 .231 against .228; P512 .253 against .231; ae512
      .259 against .240; c512 .199 against .182.
    - At step 20,000, E512 retrieves new subjects at top-1 .99–1.00; c512 at .72–.84.
    - E512 at step 10,000 reads above its step 20,000 on the whole table: held out +.0087 [+.0026, +.0142]. Its
      held-out InfoNCE rose from .10 to .18 between the two.
    - P512's best-reconstruction checkpoint (step 8,000) reads the own parts .019 below its final.
    - Training buys: E512 − U512 is +.157 whole and +.171 own; ae512 − its untrained twin is +.120 and +.141.
  - **The readout's grid** is stage 187's (`panel_check.LooKernel`: gamma × width .25–1, alpha .01–1).
    - The chosen settings were not saved, so whether they sit at the grid's end is unknown. Stage 254 found that
      problem in the box readout.
    - In stage 257's made-up worlds, the repair moved comparisons of different widths by .01–.03. Δ_net (.046, .069)
      is larger, and these four codes have one width. Δ_loss's "none" is the fragile word.
  - **Next, as the rule wrote it (not yet asked for):**
    - The fix waits until E512's seed agreement and memorisation are read.
    - Find where C's network drops the anatomy, without training.
    - Measure the prediction term's share only if that does not settle it.
