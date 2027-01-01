# Methods facts for the appendix (27 December 2026)

Read from the scripts and stage notes. Nothing was run. Paths are relative to `out/burden_feasibility_20261102/`; paths starting with `eval/`, `models/`, `training/` are relative to the repository root. "Not found" means that I did not find it in the files I read. "Worked out by me" means arithmetic on settings in the files.

**Names used below.** *Main encoder*: the network with pooling of rare local deviations (the recipe of stages 76 and 97). *Plain encoder*: four convolutions, flatten, one linear map (stage 267 onwards).

**Seven places where stages differ. Please check the draft against these.**
1. ADNI whole brain at 2 mm: early runs (R_stop, stages 267 and 272) move scans by up to 6 mm and are read at the lowest held-out loss. The later pair (stages 333, 344, 353) moves them by up to 3 mm and is read at the last step.
2. Bias on ADNI: stages 304 and 318 use the usual penalty. Stages 323, 328, 339, 344, 349, 353 and 371 report the gentler one.
3. The bias rule is tested with the usual penalty only (stages 304, 318, 365, 371). With the gentler one it says too much bias is left.
4. The average is over 84 measures in stages 304 to 353, and over all 253, four families alike, in stage 371.
5. Reading is averaged over 192 readable measures (stages 281, 305, 330, 333), or over the 84 (stages 339, 344, 353).
6. "Own part" has a different definition in the simulation, in the ADNI reading and in the group comparison (section C).
7. The simulation's treatment effect uses a doubly robust estimator. ADNI's uses a residual-on-residual slope.

---

# A. Simulated brain scans

## A1. Factors, graph and styles

**Set.** 2,000 training, 400 validation and 1,000 test people. Scans are 64 × 64 × 64 voxels. Coordinates run from −1 to 1 on each axis. Data seed 42.

**Graph.** Brain size → ventricles. Brain size → cortical thickness. Ventricles → lesion burden. Lesion burden → temporal shape. Thickness → temporal shape. Temporal shape → sulcal width. Left–right asymmetry stands alone. That is six links.

**Equations.**
- Brain size and left–right asymmetry are drawn from N(0, 1).
- Every other factor = leaky ReLU(weighted sum of its parents) + 0.4 × N(0, 1). The leaky slope is 0.2.
- Weights are drawn at random and scaled to unit length, once, with seed 42. The file stores the seed, not the weights. I recomputed them earlier: brain → ventricles +1; ventricles → burden +1; brain → thickness +1; temporal = +.201 × burden − .980 × thickness; sulcal = −1 × temporal.
- A factor's own part is its own noise term. For brain size and left–right it is the whole factor.
- Every factor goes through tanh before it is drawn, so each range below is bounded.

**How each factor is drawn** (lengths in coordinate units; one voxel is 2/63 = .032)

| factor | what it changes | range |
|---|---|---|
| brain size | radius of the white matter | .50 ± .10 |
| ventricles | radius of the ventricles | .20 ± .08 |
| cortical thickness | thickness of the grey shell | .15 ± .06 |
| lesion burden | volume of one ball in the white matter, near voxel (27, 22, 37) | radius .10 × ((tanh z + 1)/2)^(1/3) |
| temporal shape | a smooth bump on both sides (SD .18, centre at x ±.30, y .05, z −.35) | boundary moves up to ±.12 |
| left–right | boundary moves opposite ways on the two sides | up to ±.08 |
| sulcal width | half-width of fixed clefts cut into the cortex, filled with fluid, to .8 of its depth | .031 ± .019 (radians of the cleft pattern) |

- The lesion sits at the white-matter voxel nearest to that place that can hold a full-size ball. Its edge is one voxel soft. A person whose lesion does not fit is drawn again.
- The random folding used in other image sets is switched off here.

**Styles.**

| tissue | T1-like | FLAIR-like |
|---|---|---|
| fluid | .1 | .1 |
| white matter | .8 | .4 |
| grey matter | .5 | .8 |
| midline fissure | .3 | .3 |
| lesion | .4 | 1.0 |

Each scan also gets its own look, drawn independently for the two scans of a person:
- gain 1 + .3 × clamp(N(0,1), −1, 1);
- brightness shift .1 × clamp(N(0,1), −1, 1);
- Rician noise with SD .01 + .05 × |N(0,1)|;
- then an average over 3 × 3 × 3 voxels.

A smooth brightness field exists in the generator but is switched off in this set. Intensities are shifted and scaled by one mean and one scale (99th percentile of the absolute deviation), taken from the first 64 training people. Voxels outside the brain are 0.

*Scripts:* `bank.py` (`--causal --field off --lesion-position fixed`), `eval/synthetic/synthetic_dataset.py`.

## A2. Dimmed factors

**Sulcal width.** The number multiplies the factor's amplitude, that is the .019 above. The mean cleft width stays. At × 0.4 the half-width varies by ± .0077 instead of ± .019 (worked out by me). People, factors, looks and noise are the same at every strength.
- Stage 279: × 0.05. Stage 303 uses the codes trained on this set.
- Stage 295: × 0.1, 0.2, 0.4 and 0.63 (exactly 0.6324555).
- Stage 326: × 0.4, 0.2 and 0.1, on scans that also hold the second version of the spot.

*Scripts:* `causal/stage279/build279.py`, `causal/stage295/NOTES.md`, `causal/stage326/NOTES.md`.

**The added spot, first version (stages 283, 296, 351).**
- An eighth factor, drawn from N(0, 1) and linked to nothing.
- A second ball in the white matter, at the voxel nearest (40, 32, 37) that is clear of the lesion.
- Radius = .09 × ((tanh(g × z) + 1)/2)^(1/3).
- It has the lesion's own tissue value in both looks (.4 in T1, 1.0 in FLAIR) and the same soft edge.
- **Full strength is g = 1. The dim version is g = 0.275.** The number multiplies the factor before the tanh. So the spot's size varies less from person to person. Its contrast and place do not change.
- 0.275 was chosen so that the spot changes the scans about .45 times as much as lesion burden does.

*Scripts:* `causal/stage283/spot.py`, `causal/stage283/build283.py`.

**The added spot, second version (stages 302, 326).** Its value is .6 × brain size + .8 × its own noise, so brain size causes it. Largest radius .06, g = 0.4, centre (35, 38, 38).

*Scripts:* `causal/stage302/NOTES.md`, `bank_causal_nofield_fixedpos_s302a_cube/bank302.json`.

## A3. The easy cue (stage 307)

- The cue is the lesion's place. In the easy set the lesion ball sits at a random white-matter place in each person, the same in both scans. In the usual set it sits at one fixed place.
- Spread of the place: SD 12.1 voxels when random, 2.7 when fixed. (Stage 283 gives 3.0 for the fixed place over all 3,400 people.)
- The people and their factor values are the same in both sets.
- 19 saved codes for the random place (12, 13, 14 or 16 units) and 15 for the fixed place (10 units). So width differs too.

*Script:* `causal/stage307/NOTES.md`.

---

# B. Networks and training

## B1. Main encoder

- One convolutional network per scan type. Both start from the same weights.
- **Input, two channels:** the scan, and a residual of the scan. The residual is the scan (z-scored over its own brain) minus the training mean minus its projection on the 16 largest principal components of the training scans, scaled to SD 1. No label is used.
- **Layers:** convolution to 32 channels (kernel 4, stride 2), group normalisation, ReLU. Convolution to 64 channels (kernel 4, stride 2), group normalisation, ReLU. Convolution 64 → 64 (kernel 3, stride 1), group normalisation. Then two residual blocks (kernel 3, 64 → 32 → 64), each multiplied by a learned number that starts at 0. Output: 64 channels on a 16 × 16 × 16 grid.
- **Pooling, 448 numbers:**
  - the mean of each channel (64);
  - tail means (384). Each inner grid cell is z-scored with a running mean and SD for its own place, channel and scan type (momentum .01). For thresholds t = 2, 3 and 4, above and below, the value is log(1 + 100 × mean of max(z − t, 0)). Inner cells are the 303 cells whose mean brain share is at least .9.
- Batch normalisation without learned scale, separately for the two scan types.
- **Head, shared by both scan types:** linear 448 → 100, leaky ReLU, linear 100 → N + 4. The first N numbers are the code. The loss sees only these.
- In the loss, each unit is standardised over the batch, per scan type.

*Scripts:* `warm.py` (class `TailCode`), `residual.py`, `residual_bank.py`, `models/multiview_encoder.py`, `models/vqvae.py` (class `Encoder`).

## B2. Plain encoder

- Input: the scan alone. One network per scan type, both from the same starting weights.
- Four convolutions, kernel 4, stride 2, padding 1, with 16, 32, 64 and 64 channels, GELU after each. Flatten. One linear map to the N units. No normalisation layer, no pooling, no head.

| scans | edge in voxels | extra layer | numbers before the linear map | units | weights per scan type |
|---|---|---|---|---|---|
| simulation | 64 | none | 4,096 | 8 to 128 | about 460,000 at 8 units (stage 277 notes) |
| ADNI 2 mm | 96 | none | 13,824 | 512 | 7.5 million, of which the linear map is 7.1 million (stage 267 notes) |
| ADNI 1 mm | 192 | a fifth convolution, 64 → 64, same kind, with GELU | 13,824 | 512 | 7.8 million (worked out by me; not written down) |

*Scripts:* `causal/stage313/warm.py` (class `FlatEncoder`), `causal/stage267/NOTES.md`, `causal/stage277/NOTES.md`, `causal/stage276/job_train.sh`.

## B3. Contrastive loss and batches

- InfoNCE. Cosine similarity, temperature .1. Both directions (T1 → FLAIR and FLAIR → T1), summed.
- The wrong answers are the other 31 people's codes from the other scan type only.
- **Extra prediction loss: main encoder only, weight 1.** From each scan's code, one linear map predicts the 64 channel means of the *other* scan's network. The target comes from a slowly moving copy of the network (momentum .996), from the unmoved scan, without gradient, whitened with running statistics (ridge .1, momentum .01). The error is squared and averaged over both directions.
- The plain encoder has no prediction loss.
- **Batches of similar people.** One person and the 31 nearest training people. Nearness is the Euclidean distance between current codes, T1 and FLAIR side by side, each unit standardised. The neighbours are worked out again every 500 steps. Each training person is the anchor once per pass, in shuffled order.
- Some runs use random batches instead: arms of stages 302, 326 and 345, the simulated part of stage 352, and the tuned autoencoder.

*Scripts:* `warm.py`, `causal/stage313/warm.py`, `data/cluster_batches.py`, `training/losses.py` (`infonce_base_loss`).

## B4. Optimiser, moves and saved step

- AdamW, learning rate 1e-4. No weight decay is set for these runs, so PyTorch's default applies (.01). Gradient norm clipped at 2. Batch: 32 people. 20,000 steps, a checkpoint every 2,000.
- Longer runs exist: 50,000 steps and more in stage 326.
- **Moves.** Every scan is shifted and turned on its own, so T1 and FLAIR of one person move differently. Each axis is drawn evenly. Trilinear, 0 outside.

| runs | shift per axis | turn per axis |
|---|---|---|
| simulation | up to 2 voxels | up to 3° |
| ADNI 2 mm, stages 267, 272, 305 | up to 3 voxels = 6 mm | up to 3° |
| ADNI 2 mm, stages 333, 344, 353, 355, 364 | up to 1.5 voxels = 3 mm | up to 3° |
| ADNI 1 mm, stages 276, 313, 330 | up to 3 voxels = 3 mm | up to 3° |

- **Which step is read.** Simulation: the last step. ADNI, early rule (stages 267, 272, 290, 305, 330): the checkpoint with the lowest InfoNCE on the 275 validation people, the earlier one on a tie. This gives 8,000 / 16,000 / 8,000 for the 2 mm runs with 6 mm moves and 16,000 / 10,000 / 12,000 for the 1 mm runs (seeds 42 / 1 / 2). ADNI, later rule (stage 344's main rows, and stage 371's question 1): the last step.

*Scripts:* `causal/stage276/job_train.sh`, `causal/stage333/job_train.sh`, `causal/stage333/NOTES.md`, `causal/stage313/warm.py` (`jitter`).

## B5. Autoencoders

**Loss, the same everywhere.** Squared error, weight 1.1 inside the brain and .1 outside, averaged within each person. In the landscapes (section H) it is the plain mean squared error.

**Simulation (stage 123).**
- The main encoder, with its residual channel, pooling and head. One decoder per scan type.
- Decoder: linear N → 64 × 4³, GELU, then four transposed convolutions (kernel 4, stride 2) with 64, 32, 16 and 1 channels, GELU between.
- AdamW 1e-4, random batches of 32, no moves, no contrastive term, 20,000 steps.
- Stage 306, 64 units: the same, but 60,000 steps. The learning rate is 1e-4 up to step 30,000, then falls in a straight line to 0. Its check "trained enough" failed.

*Scripts:* `causal/stage123/ae_bank.py`, `causal/stage123/job.sh`, `causal/stage306/NOTES.md`.

**ADNI.** All use the plain encoder with a mirrored decoder.

| name | scans | how trained |
|---|---|---|
| older autoencoder (stage 175) | 2 mm | each scan type trained by itself, AdamW 1e-3, random batches of 32, no moves, at most 1,000 passes, stopped after 50 passes without a better validation loss; the best pass is kept |
| matched autoencoder (stage 344) | 2 mm | the contrastive job of stage 333 with only the loss changed: the moved scan goes in, the unmoved scan must come out; similar-people batches; 1e-4; 20,000 steps |
| matched autoencoder (stage 313) | 1 mm | the contrastive job of stage 276 with only the loss changed, fifth convolution included |
| tuned autoencoder (stage 353) | 2 mm | as stage 344, with random batches, 3e-4 and 40,000 steps |

**The three set-ups of stage 353** (seed 42, 20,000 steps each):

| | batches | learning rate | mean reading |
|---|---|---|---|
| A | similar people | 1e-4 | .332 |
| B | random | 1e-4 | .336 |
| **C, chosen** | random | 3e-4 | .342 |

They were trained on 941 of the 1,121 training people. The other 180 chose the set-up. The final runs used all 1,121 people, seeds 42, 1 and 2, 40,000 steps. Decoder size, other losses and other moves were not tried.

*Scripts:* `causal/stage175/train_ae.py`, `causal/stage313/NOTES.md`, `causal/stage344/job_train344.sh`, `causal/stage353/NOTES.md`, `causal/stage353/job_train353.sh`.

## B6. Readers trained with labels

**These are ridge regressions on voxels, not networks.** If the draft says "a network trained with labels", that is right only for the landscapes (section H).

- **Simulation, dimmed factors.** Ridge regression on all voxels of one scan type. Target: the factor's own part. Fitted on the 2,000 training people. Strength chosen by 5-fold cross-validation there (15 values, 1e-7 to 1, times the mean diagonal of the kernel). Scored as R² on the 1,000 test people.
- **ADNI, planted spots.** Ridge regression on voxels, with brain volume as a free term. It is told where the spots are. It mixes three looks: the average cube around the spots, each cube with its own weights, and the whole region or brain. Mix and strength by 5-fold cross-validation in the 1,121 training people. Scored on the 431 others. Cubes: 9 mm at 1 mm (stages 340, 343); 7 × 7 × 7 voxels of 2 mm in stage 355.
- **The spots.** Balls 3 mm wide at 1 mm (four spots in stages 343, 345, 349), or 8 mm wide at 2 mm (32 spots in stages 355, 364). Amount = normal distribution function of the standardised (.6 × brain volume + .8 × random part), the same in all spots of a person and in both scans. Only the random part is scored. The full amount is the median contrast of real lesions of that size: T1 −.22 and FLAIR +.89 for 3 mm; T1 −.313 and FLAIR +1.041 for 8 mm, in SDs of the scan's brain voxels.

*Scripts:* `causal/stage279/readable.py`, `causal/stage340/spot340.py`, `causal/stage343/spots343.py`, `causal/stage355/spots355.py`.

---

# C. Reading a code

## C1. Simulation

- Kernel ridge regression with a Gaussian kernel. Code and targets standardised.
- Penalty from {.001, .01, .1, 1}. Kernel width gamma from {.003, .01, .03, .1, .3, 1}. Both chosen by 3-fold cross-validation inside each training fold.
- Five outer folds (shuffled, seed 0) over the 1,000 test people. No network was trained on them. The reader is fitted and scored within these 1,000, never on the same person.
- **Own part:** the factor's own noise term in the equations of A1.
- **Kept (or held):** the own part reads R² ≥ .40 from T1 and from FLAIR, each scan alone.
- **Complete:** two numbers must both be ≥ .40, in both scans. (1) The R² of the worst-read direction in the space of all own parts. (2) The same within the plane of ventricles and burden. This is stricter than "every factor is kept", because a mixture of factors can be lost.
- Stage 326 uses more kernel widths and mixtures of two for codes joined from regions, so its counts are not on the same footing.

*Scripts:* `causal/stage96/nonlinear_complete.py`, `own_directions.py`.

## C2. ADNI

**Reader, two steps.**
1. A straight line (ridge). Penalty from 17 values, .001 to 100,000.
2. The curved step: a Gaussian-kernel ridge on what the line leaves. Width from {1/16, 1/8, 1/4, 1/2, 1, 2, 4} divided by the number of units. Penalty from {.001, .01, .1, 1, 10, 100}.

- All settings are chosen for each measure separately, by leaving out one person at a time within the fitting people.
- For region codes, the curved step may also use the mean of one kernel per block of 32 units. Whole-brain codes get the same choice in those comparisons (stages 305, 330, 333, 350).
- Each unit is standardised on the fitting people.

**People.** 982 people with FreeSurfer measures: 710 the networks were trained on, 272 they were not. Five folds over all 982 (seed 141). Everybody is predicted by a reader that did not see them. Scores use only the 272.

**What is taken out first.** Volumes and areas enter as log(1 + x), thickness as it is. Then the straight line on log head size (FreeSurfer's intracranial volume), fitted on the training people, is subtracted. **Age and sex are not taken out.** For UC Davis lesion volume, scanner variables are taken out instead (site, both protocols, ADNI4 protocol, study phase, field strength).

**One scan and both.** One scan: T1 alone and FLAIR alone are read separately and the two results averaged. Both scans: the two codes side by side, 1,024 units for a 512-unit code.

- Stages 314, 315 and 328 differ. There each model is read in the way that suits it best: contrastive codes averaged into one, autoencoder codes side by side.

**Runs.** Three seeds (42, 1, 2). The middle of the three is reported.

*Scripts:* `causal/stage260/score260.py`, `causal/stage281/core281.py`, `causal/stage187/code_to_code.py`, `causal/stage187/own_parts.py`, `causal/stage304/quick/both304.py`, `causal/stage315/`, `causal/stage328/NOTES.md`.

**Own part, ADNI. Three definitions exist.**

| where | definition |
|---|---|
| reading tables (stages 187, 281, 305, 314, 330, 333) | the standardised measure minus its projection on the five main patterns (principal components) of the table of 253 measures, fitted on the training people |
| groups of people (stages 360, 369) | the measure minus a straight line on the other eleven of twelve measures, fitted on all 982 people |
| early region stages (156, 235) | the measure minus a kernel-ridge prediction from the other groups of measures, cross-fitted |

**Readable measures.** A measure counts as readable if the scan's 64 principal components read it at R² ≥ .10 in at least one scan type. That leaves 192 whole measures and 37 own parts.

*Scripts:* `causal/stage187/own_parts.py`, `causal/stage360/adni360.py` (`own_parts`), `causal/stage235/core235.py`.

---

# D. Causal tests

## D1. Simulation

**Confirmed:** stage 306 calls the functions of `eval/causal/tabular_benchmark.py`: `simulate_tabular`, `make_folds`, `estimate_ate`. Effect 1, no variation in effect, confounding 1, overlap .1.

**Treatment and outcome.**
- S = the sum of the seven standardised factors, each with a random sign, scaled to SD 1. The signs are drawn again for every study.
- Three table columns: t1 ~ N(0,1); t2 = .6 t1 + .8 N(0,1); t3 ~ N(0,1).
- L = S + (t1 + t2)/√3.2.
- Chance of treatment = .1 + .8 × logistic(L).
- Outcome = L + .5 t3 + 1 × treatment + N(0,1). The true effect is 1.

**Estimator.** Doubly robust (AIPW), 5-fold cross-fitting, folds balanced for treatment (seed 0).
- Inputs: the three table columns, each on its own scale, and the code, on one common scale.
- "rbf" features: these inputs plus 128 Nyström features of a Gaussian kernel (gamma = 1/number of columns).
- Treatment: logistic regression, C = 1. Outcome: ridge with penalty 1, one per arm. Chances clipped to .025 to .975.
- Bias = the mean estimate minus 1.

**Studies.** Stages 303, 307 and 329: seeds 0 to 99 with 1,000 people. Stage 306: seeds 100 to 299 for the average bias; seeds 200 to 249 in four groups of 250 people for the error of one study, there with penalties chosen by cross-validation.

**The four ways of stage 329.**

| way | what it does |
|---|---|
| the paper's, usual | the estimator above |
| the paper's, gentler | the same with every penalty a tenth |
| ADNI's, usual | treatment, outcome and the three table columns are read from the code with the ADNI reader; the effect is the slope of the outcome's rest on the treatment's rest, with the columns' rests in the same line |
| ADNI's, gentler | the same, but all are read with the settings chosen for the outcome, and every penalty is a tenth |

*Scripts:* `eval/causal/tabular_scm.py`, `eval/causal/effect_estimation.py`, `causal/stage306/run/score306.py`, `causal/stage304/quick/width/width304b.py`, `causal/stage329/gentle329.py`.

**Causal graph in the simulation** (stages 99, 306, 331): the factors are read from both scans on half of the 1,000 people and the graph is drawn on the other half. Stable PC, Fisher's z, threshold .05. 50 studies (seeds 100 to 149). The table also holds two made-up causes of image factors. F1 counts all links, unlike the ADNI score in D4.

*Scripts:* `causal/stage306/run/score306.py` (`graph`), `eval/causal/tabular_discovery.py`.

## D2. ADNI

**One measure at a time (stages 304, 318, 323, 328, 339, 344, 353, 371).** M is one real brain measure with head size taken out, scaled to SD 1.
- Chance of treatment = .1 + .8 × logistic(M).
- Outcome = M + 1 × treatment + N(0,1).
- 100 studies per measure. The draws depend on the measure's name only, so every code meets the same studies.
- **Covariates always adjusted for: none.** Age and sex are not used. Exception: stage 349 adjusts for brain volume beside the code.

**Five measures at once (stage 323, "several"; used again in stage 365).** 84 sets: each of the 84 measures plus four others drawn at random. u and v are two sums of the same five measures. Each sum has its own random sizes (even, 0 to 1); the sign of each measure is shared. Both are scaled to SD 1, and drawn again until they correlate at .5 or more. Treatment follows u, outcome follows v, in the equations above. 50 studies a set. Stage 323 also has a "cut-off" study (the highest or lowest quarter against the rest) and a "small" study (only the 272 people).

**Estimator.** The reader of C2 predicts treatment and outcome from the code, in five folds over the 982. The estimate is the slope of the outcome's rest on the treatment's rest in the 272, through zero. Bias = the mean over the studies minus 1. With nothing adjusted it is about .63.

**Usual penalty.** Chosen for treatment and outcome separately, by leaving one person out.

**Gentler adjustment ("a tenth").** Two changes. (1) The settings chosen for the outcome are used for the treatment as well. (2) Every penalty, of the line and of the curved step, is multiplied by .1. The kernel width is not changed.

**Averages.** Stages 304 to 353: the plain mean over the 84 measures of FreeSurfer's 253 that R_stop and the older autoencoder read best (35 volumes inside the brain, 24 areas, 24 cortical volumes, 1 thickness). Stage 371: first the mean within each family, then the mean of the four families, so each family counts one quarter: 48 volumes inside the brain, 69 areas, 68 cortical volumes, 68 thicknesses.

**Intervals.** Stages 304, 318, 323: 1,000 resamples of the 272 people, runs fixed. Stages 344, 353, 371: 1,000 draws of people and of the three runs together. The reader is not fitted again in each draw. Stage 371 part B, which fits it again (100 resamples, 20 studies), was submitted on 27 December; its result is not in the notes I read.

*Scripts:* `causal/stage304/quick/bias304.py`, `causal/stage323/ways323.py`, `causal/stage323/studies323.py`, `causal/stage344/fair344.py`, `causal/stage371/all371.py`, `causal/stage371/NOTES.md`.

## D3. The bias rule

**One confounder on ADNI (stages 304, 318, 371):** bias left = price × (1 − R²).
- Price = the bias with nothing adjusted, for that measure, in the same people.
- R² = how well the measure is read from the code in the 272.
- The miss is |bias found − rule|, averaged over the measures within each run; then the middle of the runs. Limits: .05 in stage 304, .04 in stage 371 (over the 169 measures outside the 84).

**Five confounders (stage 365):** bias left = price × unread share, with

unread share = Σ (u − û)(v − v̂) / [Σ u v − (Σ u)(Σ v)/n].

u drives the treatment, v the outcome. û and v̂ are read from the code, each with its own settings. Limit for the miss: .04. With u = v this is the formula for one confounder.

**Simulation, one lost factor (stages 303 and 341).**
- Two versions of each study: the factor drives both treatment and outcome (on), or neither (off).
- Price = [bias added by leaving out the true factor, on minus off] / [share of the factor that the other true factors do not predict]. The bias here comes from the true factors, not from a code. In stage 303 that share is .655.
- Unread share = 1 − R² of the whole factor (not its own part) read from the code.
- Rule: the bias that goes away when the true factor is supplied, on minus off = price × unread share. The whole interval of the difference must lie within ±.02.

**Easy cue (stage 307).** Price = the bias with nothing from the scans. Unread share = 1 − R² of S, the sum that drives treatment and outcome. Burden is left out of S there: six factors drive the studies.

**Tiny spots (stage 349).** The one-confounder rule is shown beside the result and not judged.

*Scripts:* `causal/stage304/quick/bias304.py`, `causal/stage365/five365.py`, `causal/stage365/read365.py`, `causal/stage303/cost303.py`, `causal/stage341/cost341.py`, `causal/stage307/NOTES.md`.

## D4. Causal graph on ADNI (stages 331, 339, 344, 353)

- **Seven brain variables:** total grey matter, left lateral ventricle, white-matter lesion volume, left hippocampus, left entorhinal thickness, left thalamus, left superior frontal area. They are read from the code, as in C2.
- **Five made-up variables:** t1, t2, t3 as in D1, a continuous treatment and a continuous outcome.
  - treatment = a × (one brain measure) + b × t1 + N(0,1);
  - outcome = c × (another brain measure) + d × t2 + .5 t3 + 1 × treatment + N(0,1).
  - a, b, c and d have random signs and sizes from .5 to 1. The *measured* values drive them, not the read ones.
- 400 studies (seeds 0 to 399), the same for every code. Graphs are drawn in the 272.
- **Method:** stable PC, Fisher's z, threshold .05. Only whether a link exists counts, not its direction.
- **Score:** F1 = 2 × hits / (2 × hits + false links + missed links), over the 35 possible links between a brain variable and a made-up variable. Two are true in each study. Links between brain variables are not scored, because their truth is unknown. Averaged over studies, then over runs.
- **Interval:** 400 random subsets of 80% of the 272 people; twice the SD over the subsets is the standard error. Stage 331 stops there. Stages 344 and 353 add the spread of the three runs and use Student's t with Satterthwaite's degrees of freedom.

*Scripts:* `causal/stage331/graph331.py`, `causal/stage331/pc331.py`, `causal/stage344/fair344.py`.

---

# E. ADNI data

- **People:** 1,552, each with one T1 and one FLAIR scan (3,104 scans).
- **Split,** made by person (seed 0, 20% validation, 10% test, before exclusions): 1,121 training, 275 validation, 156 test. The 431 "new" people are validation and test together. The 275 were used to pick the saved step in the runs with early stopping.
- **Smaller groups:**

| people | who |
|---|---|
| 982 | with FreeSurfer's whole table after quality control, and both scans within 30 days: 710 training, 272 new |
| 792 | of the 982, with APOE4, age and sex known (320 carriers) |
| 642 | of the 982, with amyloid status, age, sex and APOE4 known (261 positive) |

- **Preparation, in order:**
  1. DICOM to NIfTI (dcm2niix), reorientation.
  2. Each scan is registered to the MNI ICBM 152 linear T1 average with NiftyReg `reg_aladin`, rigid only, so volumes are not changed. T1 and FLAIR are registered separately, not to each other.
  3. Skull stripping: FSL BET (−f .5, −g 0), then SynthStrip 1.6 on BET's output for the mask.
  4. N4 bias correction inside the mask (SimpleITK, fitted on a copy shrunk three times, 4 × 50 iterations).
  5. For 2 mm: the mean over the brain voxels of each 2 × 2 × 2 block. A block is brain if at least half of it is.
  6. The centre box: 96 × 96 × 96 voxels at 2 mm, 192 × 192 × 192 at 1 mm.
  7. Each scan is z-scored over its own brain voxels, at its own resolution. Outside is 0.
- **Left out:** people whose T1 and FLAIR masks overlap with a Dice below .9, or with a mask under 300 mL.
- **Known limit:** the two scans of a person are not exactly aligned (1.4 mm at the median; stage 340).
- **FreeSurfer:** version 7, ADNI's table UCSFFSX7 (made by UCSF, not by us). Latest run per image, matched to the T1 scan. A failed overall check removes the person; a failed lobe check removes that family of measures. The exact release (7.x) was not found.
- **The 253 measures** (head size itself is not one of them): 48 volumes inside the brain (ventricles and fluid, deep grey, hippocampus, amygdala, cerebellum, brainstem, corpus callosum, white matter, total grey, lesion load), 69 areas, 68 cortical volumes, 68 thicknesses.
- **The 192** are those the scan's 64 principal components can read (C2). By kind, as far as stage 333's table lists them: 33 thickness, 60 area, 55 cortical volume, 6 ventricles, 11 medial temporal, 7 deep grey. These add up to 172; the other 20 are not broken down there.
- **Time between T1 and FLAIR:** the median was not found. Written down: 1,412 of the 1,552 have both scans at the same visit (at most 30 days apart) and 140 have more than 30 days between them.
- Five pairs of near-identical T1 scans (correlation ≥ .80) are among the 1,121 training people (stage 353), and five among the 982 (stage 371).

*Scripts:* `adni_bank.py`, `HANDOFF_log.md` (10 December), `causal/stage138/NOTES.md`, `causal/stage173/NOTES.md`, `HANDOFF_archive_20261210.md`, `causal/stage371/measures371.json`. Outside the repository: `mri_preproc/ADNI-preproc/scripts_preproc/registration2.py`, `helpers.py`, `skull_strip.sh`.

---

# F. The sixteen regions

- **How made.** k-means with 16 groups on voxel coordinates, 10 starts, seed 156, on the 2 mm grid. Only voxels count whose SD over the training people is above 2% of the largest SD in either scan type. No label, no FreeSurfer.
- **Size.** 16,348 to 19,844 voxels of 2 mm each, about 131 to 159 mL (mL worked out by me).
- **Networks.** One pair of plain encoders per region (T1 and FLAIR), 32 units a scan. The 16 codes side by side give 512 units, as many as the whole-brain code. Loss, batches and optimiser as for the whole brain. Similar people are picked from the region's own code.
- **2 mm (stage 305):** the whole 96³ scan goes in, 0 outside the region. Moves up to 6 mm.
- **1 mm (stage 330):** the same regions, each 2 mm voxel as eight 1 mm voxels. The region sits in the middle of a window of 96³ voxels of 1 mm, so four convolutions are enough. Moves up to 3 mm.
- Each region's network is read at its own best step (lowest held-out loss).
- **Region autoencoder (stage 352):** the 1 mm set-up with only the loss changed, plus a decoder per region. One copy (seed 42).
- **Simulated scans (stage 326):** another cut, made in the same way (stage 151): k-means with seed 151 on 84,295 voxels, 16 regions of about 5,000 voxels.

*Scripts:* `causal/stage156/region_adni.py` (`geometric`), `causal/stage305/region305.py`, `causal/stage330/window330.py`, `causal/stage352/NOTES.md`, `causal/stage151/parcels.py`.

**Linking regions to measures (stage 320).**
- Nodes: each region's T1 code from stage 305, cut to its 10 main components (fitted on the training people).
- Outcome: one FreeSurfer measure at a time, then a cognition score. Age, sex and APOE4 are adjusted for in every test.
- Rule: PC-simple. Every region starts linked. For d = 0, 1, 2, 3 a region loses its link if some d other linked regions explain it away (linear block test, p > .01).
- Repeated on 100 random subsets of 80% of the people, and for each of three seeds. A region is linked if it keeps its link in at least 70% of the subsets, in at least two seeds.
- Scoring: a region is *right* if it holds at least 20% of the structure, *wrong* if less than 5% of the structure lies within 1 cm of it, else *next door*.

*Scripts:* `causal/stage320/graph320.py`, `causal/stage320/homes320.py`, `causal/stage320/NOTES.md`.

---

# G. Two groups of people

## G1. Made-up groups (stage 360)

- Twelve things can differ. Each is a FreeSurfer measure or the mean of a few: brain volume, ventricles, hippocampus, amygdala, entorhinal thickness, deep grey matter, temporal, frontal, parietal and occipital thickness, white matter lesions, left minus right ventricle.
- A trial draws 400 of the 982 people without repeats. Each joins group 1 with chance logistic(x), where x is the thing's own part (C2, second definition), standardised within the trial. The groups then differ by about .83 SD in it.
- 400 trials per thing, the same for every code. 200 and 600 people are shown beside.
- In the simulation: 200 of the 1,000 test people per trial.

**Test on the whole code.**
- Units are put on one scale and turned to 128 main components, without using the groups. Plain patterns of the scans keep their own spread.
- Statistic: the squared difference between the group means in each direction, divided by the spread in that direction plus a smoothing term, summed.
- Smoothing: eight values, 10^−4.5 to 10^−1 of the total spread. The trial takes the one that stands out most against 199 shuffles of the group labels. Every shuffle picks its own in the same way.
- **Found:** p ≤ .05.

**Naming.** In the people outside the trial, a straight line gives each measure's "look": how the code changes with it, the other eleven held. The name is the measure whose look fits the group difference best. **"Finds and names" = found, and the name is the thing that was changed.**

**Beside it.** One unit at a time: Welch's t test with Bonferroni correction, the largest difference; its name is the measure that unit follows most in the other people. The scans in cubes of 8 mm. The twelve measures themselves.

**Not on the list:** the same test after a straight line on the other eleven measures.

**Real groups:** APOE4 carriers (given age and sex), amyloid (given age, sex, APOE4), dementia, older people, ADNI4's protocol. 999 shuffles for everyone together.

**Intervals.** People: twice the SD over 20 subsets of 80%. Runs: their own spread. Student's t (Satterthwaite).

*Scripts:* `causal/stage360/core360.py`, `causal/stage360/adni360.py`, `causal/stage360/sim360.py`, `causal/stage360/NOTES.md`.

## G2. The hippocampus check (stage 369)

- **V** is hippocampus volume (left and right, head size taken out, one scale).
- **The code's reading of V.** Learned and read in different people: 5 folds, ten different splits, the ten readings averaged. Two readers are tried: a straight line on 128 main components, and the curved reader of C2. The one with the better R² is used, whatever it says about the groups. Here it was the curved one for both codes.
- **The blurred copy.** V plus random noise. The noise is sized so that the copy's squared correlation with V equals that of the code's reading. So it is what the reading would be if the code held all of V equally well, only blurred. In the draws the noise is new each time, the same for every code.
- **V in three parts that add up:** *rest* (a straight line on nine other measures), *neighbours* (what amygdala and entorhinal thickness add), *own* (what is left).
- **Size of a difference, d:** the group's coefficient in a straight line on group and covariates, divided by the spread left within the groups.
- **Found:** a 5% test (199 shuffles) in 400 people drawn at a time, in the right direction. 1,000 draws. Intervals: 2,000 resamples of people. The readings are not learned again.
- **A rule changed after the freeze.** The check that the blurred copy is found in at least 70% of draws failed. An amendment, written before any result was opened, then judges by d over all people. The verdict comes from the amendment.

*Scripts:* `causal/stage369/RULES.md`, `causal/stage369/AMENDMENT.md`, `causal/stage369/hip369.py`, `causal/stage369/NOTES.md`.

---

# H. Drawn landscapes (stage 341, with stage 332's scenes)

**Eight factors:** hill height, sun height, house size, tree height, cloud place, boat place, disc size, stripe width.

**Graph and equations** (own parts drawn evenly, mean 0, SD 1; every factor has SD 1):
- hill, sun and boat: own part only;
- house = .6 hill + .8 own; tree = .5 hill + .5 sun + .71 own; cloud = .6 sun + .8 own;
- disc = .6 house + .8 own; stripes = .6 cloud + .8 own.

**Pictures.** 64 × 64 pixels, one grey channel. Two looks: *painted* (filled shapes on light paper) and *ink* (outlines on dark paper).
- Each look draws every factor with an error of its own (SD .3 of the factor's), so the two looks correlate .92 on a factor.
- Each picture has its own contrast (1 ± .15) and brightness (± .08). Pixel noise SD .005.
- **Dimming** multiplies the contrast of the disc or of the stripes (× 0.1, 0.05, 0.02), not their size. This differs from the brain scans.
- New scenes all the time: a new pool of 2,000 every 500 steps. 1,000 fixed held-out scenes.

**Networks.** One per look, same starting weights. Four 2D convolutions (kernel 4, stride 2; 16, 32, 64, 64 channels), GELU, flatten (1,024 numbers), one linear map to 11 units.
- Contrastive: InfoNCE as in B3, temperature .1, no prediction loss, no moves.
- Autoencoder: the same encoder with a mirrored decoder. Plain mean squared error, on the picture minus the mean picture, divided by one SD.
- Label-trained network: the same encoder with eight units, each trained to follow one factor (squared error on standardised values).
- AdamW 1e-4, gradient clip 2 per run, batches of 32 drawn at random, 50,000 steps. Settings still rising went on to 100,000. Ten runs per loss and strength, three label-trained ones.

**Reading.** Kernel ridge, five folds over the 1,000 held-out scenes, settings chosen inside by three folds. Width from {.01, .03, .1, .3, 1, 3, 10}/units, penalty from {.0001 to 10}. **Kept:** own part ≥ .40 in both looks. **For ten runs:** held 8 to 10, in part 3 to 7, missed 0 to 2 and no longer rising.

**Simulated treatment and outcome.** As in D1 with eight factors in place of seven, 100 studies, the same estimator. Two versions: the missed factor drives both, or neither. Rule: D3, stage 303's form. Codes are read at the step where the codes that hold the factor leave the least bias in the "off" version.

**Step 2** (same stage): similar batches, an autoencoder of 64 units, training on one quarter of the picture, and training to 600,000 steps. Similar batches failed the training check, so they are not read.

*Scripts:* `causal/stage332/scenes332.py`, `causal/stage332/train332.py`, `causal/stage332/read332.py`, `causal/stage341/train341.py`, `causal/stage341/cost341.py`, `causal/stage341/rules341.py`.

---

# I. Intervals

All are 95%. Unless the table says otherwise they are percentile intervals.

| result | what is drawn again | how many |
|---|---|---|
| simulation, bias (stages 303, 306, 329, 341) | training runs and studies together; people fixed | 10,000 |
| easy cue (stage 307) | codes within each group, and studies; people fixed | 10,000 |
| ADNI, one code or one pair (stages 281, 304, 305, 318, 323, 328, 330, 365) | the 272 people; runs fixed (the middle of three) | 1,000 |
| ADNI, fair pairs (stages 344, 353, 371) and stage 333's shares | the 272 people and the three runs | 1,000 |
| ADNI graph, stage 331 | people, by subsets of 80%; ± 1.96 × twice the SD | 400 subsets |
| ADNI graph, stages 344 and 353 | the same, plus the spread of the three runs; Student's t | 400 subsets |
| groups of people (stage 360) | people, by subsets of 80%, plus the spread of runs; Student's t | 20 subsets |
| hippocampus check (stage 369) | people; readings not learned again | 2,000 |
| tiny spots, readers (stages 340, 343, 355) | the 431 new people | 1,000 |
| tiny spots, networks (stage 345) and their bias (stage 349) | the 431 new people and run numbers | 1,000 |
| planted spots, three seeds (stage 364) | people by 1,000 resamples, plus the spread of the three paired gaps; Student's t | 1,000 |
| regions linked to measures (stage 320) | people, by subsets of 80%; ± 1.96 × twice the SD | 100 subsets |

- In no finished ADNI result is the network trained again, or the reader fitted again, for each draw of people. The intervals leave that doubt out.
- In the simulation the 1,000 people are fixed, so the intervals say nothing about other people.

*Scripts:* `causal/stage303/NOTES.md`, `causal/stage306/run/score306.py`, `causal/stage329/gentle329.py`, `causal/stage344/fair344.py`, `causal/stage331/graph331.py`, `causal/stage360/adni360.py`, `causal/stage364/NOTES.md`, and the notes of each stage.

---

# Not found in the files

- The median number of days between T1 and FLAIR.
- The exact FreeSurfer 7 release.
- The number of weights of the 1 mm network (my own count is in B2) and of the main encoder.

---

# Follow-up answers (27 December 2026)

**1. "Best step" in the 1 mm pairs.** Autoencoder: the checkpoint (every 2,000 steps) with the lowest *rebuilding error* on the 275 validation people. Contrastive: the checkpoint with the lowest *InfoNCE* on the same people; the earlier one on a tie in both cases. InfoNCE between the autoencoder's two codes is not used.
- Stages 313, 315 and 328 also read the autoencoder at a second step, the one where its contrastive partner (same width and seed) stopped.
- Stage 339's main autoencoder is read at that partner's step; its own best step is only shown beside.
- Stage 330 has no autoencoder. It compares contrastive codes, each region at its own lowest InfoNCE.

*From:* `causal/stage313/NOTES.md`, `causal/stage315/NOTES.md`, `causal/stage328/NOTES.md`, `causal/stage339/NOTES.md`, `causal/stage330/NOTES.md`.

**2. The rule behind "keeps every factor".** (a), (b) and (c) use the strict rule: the worst direction of all own parts at .40 or more. (d) does not.
- (a) Strict, in T1 and in FLAIR, each scan alone: 6 of 10 at 8 units, 15 of 15 at 10 units. *From:* `causal/stage295/NOTES.md`, `causal/stage277/NOTES.md`.
- (b) Strict: 5 of 10 with 10 units, 0 of 10 with 8. Sulcal width's own part alone is kept in 5 of 10 and **1 of 10**. So "0 of 10" is right for "keeps every factor" and wrong for "keeps sulcal width". *From:* `causal/stage295/NOTES.md`, "The second read".
- (c) Strict, but on **both scans side by side**. With each scan alone it is **0 of 19** against 15 of 15, and that is the count on the same footing as (a) and (b). The stage's notes word it "every own part at .40 or more", but the script tests the worst direction. *From:* `causal/stage307/shortcut307.py`, `causal/stage307/rules.txt`.
- (d) The groups are defined by the training scans: sulcal width at × 0.05 against full strength. It was checked that sulcal width's own part is below .40 in all 20 codes of the first group, and it is kept in all 25 of the second. Under the strict rule all 15 of the second group's 10-unit codes are complete, but 4 of its 10 8-unit codes miss something else, mostly lesion burden. *From:* `causal/stage303/NOTES.md`, `causal/stage295/NOTES.md`.

**3. Steps in stages 353, 344 and 371.** Yes to both. The tuned autoencoder is read at its last step, 40,000 (30,000 and 20,000 are shown beside). Stage 344's main rows read both models at step 20,000. In stage 371 each region network is read at its own best step, and question 1's pair at the last step (contrastive 20,000, tuned autoencoder 40,000). Question 2 compares the regions with the 1 mm whole-brain code at *its* own best step, not at 20,000.

*From:* `causal/stage353/NOTES.md`, `causal/stage344/NOTES.md`, `causal/stage371/all371.py`, `causal/stage371/NOTES.md`.

**4. Table 1, 1 mm, all 253 measures.** All eight numbers match `causal/stage371/out/result.json` (gentler adjustment, the four families alike).

| code | one scan / both | step read |
|---|---|---|
| autoencoder, whole brain | .454 / .428 | last step, 20,000 |
| contrastive, whole brain | .433 / .424 | last step, 20,000 |
| autoencoder, regions (one copy) | .414 / .390 | **neither**: for each region, the step where its contrastive partner stopped |
| contrastive, regions | .389 / .377 | each region's own best step |

- So the table mixes last steps (whole brain) with early stops (regions). At its own best step the contrastive whole-brain code leaves .436 / .428. Stage 371's gain from regions (+.047 / +.051) is measured against that code, not against .433 / .424.
- The region autoencoder at its own best step and at step 20,000 was scored on the 84 measures only (stage 352), not on all 253.

*From:* `causal/stage371/all371.py`, `causal/stage352/one352.py`, `causal/stage352/NOTES.md`.

**Correction to sections D2 and I above.** Stage 371's part B has finished (read 18:31 GMT). It fits the reader again in each of 100 resamples of people. By its rule, part A's interval stays: +.017 [+.003, +.027], clear but small. So "in no finished ADNI result is the reader fitted again" is no longer true for that one comparison. The networks are still not trained again. *From:* `causal/stage371/NOTES.md`.
