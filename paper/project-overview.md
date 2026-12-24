# Multiview contrastive learning on paired brain MRI: project overview

21 December 2026

## Summary

We train a contrastive encoder on paired T1 and FLAIR brain scans and ask whether its code keeps every anatomical
factor the two scans share. Theory says it should, at the right code width. In practice it drops one factor in about
half of training runs, and the factor it drops is a weak one.

- **Setting.** Two scans of one brain share anatomy (the content) and differ in contrast (the style). Multiview theory
  (Yao et al., 2024) says a contrastive code exactly as wide as the content is a one-to-one function of it.
- **Test bed.** A synthetic brain-MRI bank with seven known factors and a known causal graph, so every claim is scored
  against ground truth. ADNI is the real-data check.

Where it stands:

1. At the matched width (8 units for 7 factors) the code keeps all seven factors in 6 of 10 runs. No change to the
   loss, the schedule or the amount of data makes this reliable.
2. Two spare units do make it reliable (15 of 15 at 10 units). An autoencoder never keeps all seven (0 of 10).
3. On the main bank only three factors are ever lost: lesion burden, sulcal width and the ventricle. With the recipe
   encoder, sulcal width drawn at × 0.05 is lost at both widths tested. Whether another network or longer training loses
   it too is a separate question (see `CLAIMS.md`, C6).
4. Losing a factor raises the bias of a downstream treatment-effect estimate from .067 / .057 to .115 / .113.
5. Being tested now: whether an encoder trained on one brain region recovers a weak local feature that the whole-brain
   encoder drops.

Numbers written as a pair are T1 / FLAIR.

## Theory in brief

- Yao et al.'s two-view result rests on two conditions. Alignment (the two views' codes agree) makes the code a
  function of the shared content at any width. Maximum entropy at the matched width makes that function one-to-one.
- The second condition needs equal dimensions and an exactly uniform code. With a finite sample the loss sees
  uniformity only at the resolution of a batch. A curved function of well-read factors can then fill the dimension
  meant for the weakest factor, and the loss cannot tell the difference.
- A wider code has room for both the curves and the weak factor. If the wide code is one-to-one and the chart (see
  Models) has a left inverse, the chart's code is one-to-one at the number of factors.
- Two views identify the shared content as a block. They do not separate the individual factors.

## Data

We use two datasets: a synthetic bank, where the true factors are known, and ADNI, where they are not.

### Synthetic bank

Each subject is a pair of 64³ volumes, one T1-like and one FLAIR-like, rendered from the same anatomy. There are 2,000
training, 400 validation and 1,000 test subjects.

The anatomy, which is the content both views share, is set by seven factors linked by a known causal graph.

![Causal graph of the synthetic bank's seven content factors](project-overview-figs/causal-graph.png)

We call a factor's own noise its **own part**: what the factor carries beyond its parents. All scores are computed on
own parts, because a code can predict a child from its parents without holding it.

| Factor | What it changes in the image | Parents | Image effect (T1 / FLAIR) |
|---|---|---|---|
| brain | brain size | none | 3,331 / 3,941 |
| left–right | left–right asymmetry | none | 1,384 / 1,649 |
| thickness | cortical thickness | brain | 598 / 514 |
| temporal | temporal-lobe atrophy (a hippocampal proxy) | burden, thickness | 110 / 91 |
| ventricle | ventricle size | brain | 102 / 29.2 |
| sulcal | sulcal width | temporal | 26.5 / 102 |
| burden | volume of one white-matter lesion | ventricle | 0.89 / 2.21 |

Image effect is the summed squared change in the scan when one own part moves by half its standard deviation either
way. Burden is the weakest by a factor of about 30.

Each view also has its own style (gain, bias and noise level), drawn independently for T1 and FLAIR. A good code keeps
the content and drops the style.

The bank comes in several variants. The matched width is the number of shared factors plus one, because the loss
compares codes by cosine similarity, which discards one dimension.

| Bank | What differs | Shared factors | Matched width |
|---|---|---|---|
| Main | lesion at a fixed site | 7 | 8 |
| Sections | lesion in one of four sections | 8 | 9 |
| Position | lesion position drawn per subject | 10 | 11 |
| Weak sulcal | sulcal amplitude × 0.05, so its image effect equals burden's | 7 | 8 |
| Second spot | a second small lesion-like spot from an independent latent, either weak (0.43 × burden's image effect) or strong (3.1 ×) | 8 | 9 |

### ADNI

Paired T1 and FLAIR scans of 1,552 people at 2 mm, split into 1,121 training, 275 validation and 156 test people.
There are no ground-truth factors. Codes are scored against FreeSurfer's 254 regional measures and clinical labels, and
with label-free measures (see Readouts).

## Models

We use two encoders. Both turn one scan into a code of N units, and both are trained with the same contrastive loss
(see Training).

![The two encoders, shown for one view; sizes are for the 64³ synthetic scans](project-overview-figs/encoders.png)

### Recipe encoder

This is the main model for the synthetic results.

- **Input.** Two channels: the scan and its normative residual. The residual is the scan minus the training mean and
  minus its projection on the 16 largest principal components of the training scans. It needs no labels and shows each
  subject's deviations directly.
- **Backbone.** One per view. Strided 3D convolutions with group normalisation and two residual layers, downsampling
  by 4 to a 16³ map with 64 channels.
- **Tail pooling.** Per channel, the average over the map plus six tail means. Each interior cell is z-scored against
  running statistics for its position and view. The pool then averages ReLU(z − t) and ReLU(−z − t) for t = 2, 3 and 4,
  log-compressed. A cell in its normal range adds nothing, so rare local deviations reach the code directly. This gives
  64 × 7 = 448 features, batch-normalised per view.
- **Head.** 448 → 100 → 18 with a leaky ReLU, shared by the two views. The code is the head's first N outputs.

### Plain encoder

A simpler reference model, and the model we use on ADNI.

- **Input.** The scan alone.
- **Network.** Four stride-2 convolutions (16, 32, 64 and 64 channels, GELU), flatten, one linear map to N units. One
  network per view, both starting from the same weights.
- It has no residual channel, no pooling and no head, and it trains without the prediction term.

### Autoencoder baseline

The recipe encoder with one decoder per view: a linear map from the code to a 64 × 4³ map, then four stride-2
transposed convolutions back to 64³. It is trained only to rebuild its own scan (squared error, weighted 1.1 where the
scan is non-zero and 0.1 elsewhere). On ADNI the baseline is the autoencoder whose encoder the plain encoder borrows.

### Chart

A label-free way to bring a wide code down to the number of factors after training.

1. Find the directions the two views' codes share, by canonical correlation analysis. A direction counts as shared if
   its held-out cross-view correlation is above .5 and above a shuffled-pairs null.
2. Train a small MLP autoencoder (k → 128 → 128 → m and back) to rebuild those directions, each standardised so that a
   weak direction counts as much as a strong one.
3. The m-unit bottleneck is the chart. We set m to the number of factors.

### Regional encoders (under test)

The brain is split into 16 parcels found without labels, by k-means on voxel coordinates. An encoder is trained on the
scan masked to one parcel. Anatomical atlases are never used to build a model, only to score it.

## Training

Everything is trained without labels. The settings below are the same for every synthetic run unless a result says
otherwise.

| Setting | Value |
|---|---|
| Loss | InfoNCE between a subject's T1 code and FLAIR code. Cosine similarity on codes standardised over the batch, temperature 0.1. The negatives are the other subjects' codes from the other view. |
| Batch | 32 subjects |
| Optimiser | AdamW, learning rate 1e-4, gradient clipping at 2.0 |
| Length | 20,000 steps, evaluated every 2,000 |
| Code width | 8 units (matched: 7 factors + 1) or 10 units (two spare) on the main bank |
| Seeds | 5 to 20 per setting, most often 10 |

Three additions sit on top of the loss.

1. **Code batches.** Every 500 steps the batches are rebuilt from the model's own code: each batch is one anchor
   subject and its 31 nearest subjects. No labels are used. The negatives are then subjects who look alike, so telling
   them apart needs the fine differences.
2. **Independent jitter.** At every step each view of each subject gets its own random shift (up to 2 voxels) and
   rotation (up to 3° about each axis), so the two views cannot be matched voxel for voxel.
3. **Prediction term** (recipe encoder only, weight 1). Each view's code predicts, through a linear map, the other
   view's average backbone features. The targets come from a momentum copy of the backbone (0.996) and are whitened,
   so every shared direction counts alike. Unlike InfoNCE, an error keeps costing after the batch has been told apart.

The recipe encoder needs its residual input, the jitter and the prediction term: removing any one breaks it. The plain
encoder trains with the loss, code batches and jitter only.

**On ADNI** we train the plain encoder at 512 units with the same loss and code batches, jitter of 3 voxels and 3°, and
three seeds. Training stops at the lowest held-out loss on the validation people, which falls between 8,000 and 16,000
steps.

**Protocol.**

- Every experiment has written pass and fail rules and a stated expectation before any of its results exist. Anything
  noticed afterwards is labelled post hoc.
- Chance levels are simulated at the real sample size before an experiment runs.
- Training is reproducible bit for bit on a given GPU type. A different GPU type changes which seeds succeed.

## Readouts

A code is scored on the 1,000 test subjects, for each view separately, and a rule has to pass in both views. Each
trained code is also compared with the same network untrained.

### On the synthetic bank

| Readout | Question | How it is computed |
|---|---|---|
| **Complete** (the headline) | Does the code hold every factor's own part, in any form, straight or curved? | Kernel ridge regression (RBF, cross-validated over 5 folds) from the code to the seven own parts. Two numbers are read: R² along the worst-read direction of the own parts' space, and R² along the worst direction in the ventricle–burden plane. Both must be at least .40 in both views. |
| **Held** (per factor) | Is one factor's own part in the code? | Kernel R² of that own part at least .40 in both views. |
| **Lost direction** | What is an incomplete code missing? | The worst-read direction's squared weights on the seven own parts. These shares sum to 1. |
| **Linear hold** | Is the code complete when read by straight lines only? | The same rule with ridge regression. Reported for description, never as the headline. |
| **Style** | Did a view's style leak into the code? | R² of the view's own gain, bias and noise level from the code, above what the code reads of the other view's style (which it can only read by chance). |

The criterion is completeness, not linear readability: a factor held in curved form still counts. The ventricle–burden
plane is read separately because failures most often blend those two factors. Every conclusion below is the same for
thresholds from .35 to .45.

### Causal cost

On the same test subjects we simulate tabular studies in which the image factors confound a binary treatment and an
outcome. The true effect is 1.

- **Effect bias.** The code, with the tabular covariates, is the adjustment set in a cross-fitted doubly robust
  estimator. Bias is the mean estimate minus 1 over ten simulated tasks. Adjusting for the tabular covariates alone
  leaves a bias of .60; adjusting for the true factors leaves −.005.
- **Discovery.** The PC algorithm on the code and the tabular variables, scored by F1 on the edges between image and
  tabular variables.

### Label-free checks

These need no ground truth.

- **Cross-seed score.** Among several runs, how well each code predicts the content the other runs share. The
  best-scoring code is the pick.
- **Chart width.** The smallest chart width that rebuilds the wide code to within .10.

### On ADNI

- **Anatomy.** Held-out R² of each FreeSurfer measure from the code, as a whole and as its own part once the table's
  main axes are removed.
- **Seed agreement.** How well one seed's code predicts another's.
- **Memorisation.** The part of a seed's code that the other seeds do not predict is that code's own part. We compare
  how well a person's T1 and FLAIR own parts agree among training people and among new people. The difference is the
  drop; its noise level is .027.
- **Shared width.** The TwoNN intrinsic dimension of the code on held-out people, calibrated on synthetic codes of
  known width.

## Key results

All numbers are on the main synthetic bank unless stated.

### 1. The matched width is unreliable; spare width is not

![Counts of complete codes by training setting; 5 to 20 seeds each, kernel readout on 1,000 test subjects](project-overview-figs/complete-by-setting.png)

- No change to training makes the matched width reliable. Beyond the settings in the chart we tried the prediction
  weight, a compressed start, a harmonic penalty, the temperature, projector heads, a sufficiency term and a frozen
  backbone. Training twenty times longer repaired one of two failing seeds.
- Which seeds succeed is a lottery. With ten times the subjects, eight of ten seeds change sides.
- The plain encoder's 16 of 20 is not clearly better than the recipe's 6 of 10 (p = .38).
- An autoencoder is never complete. It also carries style (.84 against .01 to .02 for the contrastive codes).

### 2. What a failing code loses

- It loses one direction among the own parts and spends that unit on a curved function of factors it already holds. It
  never spends it on style.
- Standard checks cannot see this. Complete and failing codes have the same covariance spectra, and the intrinsic
  dimension of 16-unit codes matches the factors' (6.36 against 6.37).
- Only three factors are ever lost. Across 70 incomplete codes the lost direction lies mainly on burden in 41, on
  sulcal width in 19 and on the ventricle in 10, never on another factor.
- Among the seven factors, loss follows image effect (rank correlation −.96).

### 3. The recipe encoder loses weak features, even with spare units

All rows are the recipe encoder at 20,000 steps.

| Bank | Weak feature | Held at the matched width | Held with two spare units |
|---|---|---|---|
| Weak sulcal (image effect equal to burden's) | sulcal | 0 of 10 | 0 of 10 |
| Second spot, weak (0.43 × burden) | spot | 1 of 10 | 4 of 10 |
| Second spot, strong (3.1 × burden) | spot | 10 of 10 | 10 of 10 |

- On the weak-sulcal bank burden is held in 20 of 20 codes and sulcal in none, although the two change the scan by the
  same amount. Image effect alone does not order what is learned.
- With eight factors the code is complete in 2 of 20 runs at the matched width and 8 of 20 with two spare units
  (p = .032), against 6 of 10 and 15 of 15 with seven factors. Spare width helps less once a weak feature is added.
- No image measure we have (total change, peak change, change per voxel) orders the weak features across kinds of
  feature. What makes a feature too weak to learn is still open.

### 4. A lost factor biases causal estimates

- Adjusting for a complete 8-unit code leaves an effect bias of .067 / .057. An incomplete one leaves .115 / .113. The
  tabular covariates alone leave .60.
- Discovery F1 on image–tabular edges is .09 to .11 lower for incomplete codes.
- The autoencoder is worse on both: bias .19 to .21 against .07 to .09, and F1 .59 to .62 against .92 to .95. The gap
  is missing content, not style: given the true factors the two match, and burden alone explains .55 to .59 of it.
- Weakening the second spot costs more when the spot is a confounder than when it is not: +.055 / +.053 of extra bias at
  9 units. Supplying the true spot removes it (stage 298).

### 5. A complete wide code can be brought down to the number of factors

- The chart of a complete wide code, at the number of factors, is complete in 28 of 28 cases. Read linearly it is
  complete in 14 of 28.
- The chart keeps the causal estimates (bias .077 / .066).
- Both steps work without labels. The cross-seed score picks the complete code in 10 of 10 pairs and 194 of 196
  triples, and the chart-width rule reads 7.
- It needs a complete wide code to start from. There is none without code batches and none on the position bank (0 of
  19 at 12 to 16 units). On the sections bank 15 of 20 are complete.

### 6. Regional codes, first comparison

- Sixteen regional codes of 8 units each, joined, are complete in 1 of 5 seeds, against 10 of 10 for one whole-brain
  code of 10 units.
- Each holds what the other misses. The whole-brain code reads burden's own part at .58 to .68, the regional code at
  .13 to .47. The regional code reads thickness at .94, the whole-brain code at .84 to .88.
- The two used different networks, so this does not yet isolate the effect of the region. The direct test is running
  (next section).

### 7. ADNI

- **Width.** The content shared by T1 and FLAIR has a width of about 25 on held-out people (20 to 31 across
  calibrations), possibly nearer 18. FreeSurfer anatomy needs only 8 to 12 units.
- **Anatomy.** Contrastive and autoencoder codes read anatomy about equally. Of 661 anatomical and clinical features,
  the best contrastive model reads 6 that the autoencoder fails, and the autoencoder reads 1 that the contrastive model
  fails. The autoencoder's own-part deficit on the synthetic bank does not show on ADNI.
- **Unnamed content.** Each code holds reproducible content the other cannot predict: a gap in R² of .129 for the
  contrastive code and .171 for the autoencoder. The contrastive code's is spread thinly over many directions, and no
  label we hold names it.
- **Memorisation.** The 512-unit contrastive code memorises its training people: a drop of .467 against a noise level
  of .027. Scan-only input with early stopping brings it to .180 and strong augmentation to .13 to .17, but every seed
  is still memorised. More subjects, a coarser final grid and a negative-free loss do not remove it.

## Running and planned

Two experiments carry the next claim: whole-brain codes lose weak features, and a regional code can recover them.

### Regional test of a weak local feature (training now)

- **Question.** Does an encoder that sees only one brain region learn a weak local feature that the whole-brain
  encoder does not?
- **Data.** The second-spot bank with the weak spot (0.43 × burden's image effect).
- **Arms.** Plain encoder, ten seeds each, 20,000 steps.

| Arm | Input | Units | Batches |
|---|---|---|---|
| Whole brain, matched | whole scan | 9 | 31 nearest subjects |
| Whole brain, spare | whole scan | 11 | 31 nearest subjects |
| Region | scan masked to the one parcel that contains the spot | 8 | 31 nearest subjects |
| Region, random batches | scan masked to the same parcel | 8 | random |

- **Readout.** The spot's own part is held if its kernel R² is at least .40 in both views.
- **Rule.** The claim holds if the whole-brain arms hold the spot in at most 2 of 10 codes at both widths and the
  region arm holds it in at least 8 of 10. If the whole-brain arms already hold it, this is not a test and a weaker
  spot is used.
- **Checks made first.** A supervised reader finds the spot from the parcel's voxels alone (.77 / .79), so the region
  does contain it. A region arm counts as trained only if it also holds brain size in at least 8 of 10 codes.
- **Known so far.** The recipe encoder on the same bank holds the spot in 1 of 10 codes at 9 units and 4 of 10 at 11.

### Feature-strength sweep (stage 295; results not committed here)

- **Question.** As a feature grows from too weak to learn to full strength, when does the code start to hold it, does
  spare width help, and which factor does the matched-width code drop?
- **Data.** Three new banks with sulcal amplitude × 0.1, × 0.2 and × 0.4. These lie between × 0.05, which is never
  learned, and × 1, the main bank.
- **Runs.** Recipe encoder at 8 and 10 units, ten seeds each: 60 runs.
- **Rule.** Sulcal counts as not learned, learned in some seeds, or learned when 0 to 2, 3 to 7, or 8 to 10 of ten
  codes hold it. Spare width is judged by comparing the number of complete codes at 10 and at 8 units.

### Also running

- **Network control for the regional comparison.** The two lesion parcels retrained with the plain encoder, to
  separate the effect of the region from the effect of the network.
- **ADNI width comparison.** The 512-unit contrastive model retrained at 256 down to 8 units, beside the autoencoder
  at the same widths.
- **ADNI memorisation.** Whether memorisation is acquired in the convolutions or in the final linear map.

### Target

ICML 2027: abstract 14 January, full paper 22 January.

## Limits

- **One synthetic generator.** All banks are variants of one renderer and one causal graph. There is no outside
  replication yet.
- **Few seeds.** Most settings have ten seeds, so a count such as 16 of 20 is compatible with a true rate anywhere
  from .56 to .94.
- **The spare-width fix is narrow.** It is reliable with seven factors. It weakens once an eighth, weak factor is
  added, and there is no complete wide code at all without code batches or when lesion position is a shared factor.
- **"Weak" has no measure yet.** Image effect orders the seven original factors but not features of different kinds.
- **Regional recovery is not yet shown.** The one comparison so far changes the network and the region together.
- **ADNI has no ground truth.** There is no completeness count on real data. On the anatomy we can measure, the
  contrastive code is no better than an autoencoder, and it memorises its training people.
- **Factors are not separated.** Two views identify the shared content as a block, not the individual factors.
  Recovering the causal graph among the factors needs labelled anchors.
- **Hardware.** Which seeds succeed depends on the GPU type.
