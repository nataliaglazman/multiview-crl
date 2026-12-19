### Stage 273: does C's higher-resolution feature extractor improve the spatial encoder on the scan alone? (rules written 19 Dec about 22:40, before this stage's code or any of its results; claimed 22:26; the user: "can you also test this", on a pasted "Improve the spatial encoder using scan-only inputs"; a desktop session forked from 2861382a)

- **Why.**
  - The user's design, pasted: "Raw scan → C's higher-resolution feature extractor → Local averaging to 6³ → Flatten →
    512 → Contrastive learning. Stage 260 suggests that C's spatial features retain useful anatomy. Now we can test
    that hypothesis with a substantially better input configuration."
  - Stage 260 part L: TailCode's pooling drops anatomy that C's map holds (Δ_pool +.053 whole, +.057 own). At 100
    components, C's map averaged to 6³ read more than E512's map (Δ_maps −.029 on both tables), though the cut kept
    74–76% of C's map's variance and only 55–58% of E's. Its fix: "a readout of the map that keeps its layout". E512 is
    one. This stage puts C's map under that same readout.
  - Stage 267 R: E512 on the scan alone (no residual channel) memorises less (median drop .305 against .467), reads
    more anatomy (held-out M .276 whole and .231 own, against .228 and .187) and its seeds agree more (a .966). That is
    the "better input configuration".
  - **Known before these rules:** every result in HANDOFF and the stage notes by 19 Dec 22:25 (stage 267's included),
    and the two networks' sizes in the table below (measured on the PC on an empty scan). Nothing of this stage.

#### The arm

- **H (the hybrid) is stage 267 R's job with one change: the network before the flatten.** R's job: stage 267's
  trainer copy, `cold 20000 2000 --pool tail --t1key t1 --real --cut-residual --jitter 3 --rotate 3 --patch-weight 0
  --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches 500 --code-neighbours 31
  --keep-checkpoints --backbone ae`.

  | | R (stage 267) | H (this stage) |
  |---|---|---|
  | network per view | E's: four stride-2 convolutions (16, 32, 64, 64 channels, GELU) to 64 channels on 6³ | C's backbone, its layers unchanged (two stride-2 convolutions of 32 and 64 channels to 24³, a 3³ convolution, two ReZero residual blocks, GroupNorm, ReLU): 64 channels on 24³; then each 4 × 4 × 4 block averaged: 64 channels on 6³ |
  | readout | flatten (13,824 values), one linear map to 512 units | the same |
  | weights before the flatten | 427,184 | 465,762 |
  | multiply-adds per scan | 0.85 G | 6.62 G (7.8 times) |

  - **Start:** C's backbone as the recipe draws it for the seed, with one input channel (the trainer's own build,
    before any residual widening). The linear map is drawn from the seed in a separate random stream, as R's network
    was, so the build leaves the global random stream where R's left it. Both views start from the same weights.
  - **Everything else is R's:** the scan alone everywhere (training, code-batch rebuilds, evaluations, export); 512
    units; InfoNCE (temperature .1, cosine on codes standardized per batch, the other view's codes as negatives); code
    batches (an anchor and its 31 nearest people in the arm's own code, rebuilt every 500 steps); each view moved on
    its own by up to 3 voxels and 3° per axis; AdamW at 1e-4 with the recipe's clip (2.0); batches of 32 people;
    20,000 steps, an evaluation and a kept checkpoint every 2,000; seeds 42, 1, 2; V100-32GB.
  - **Runs:** `adni_n4_96_codebatch_predict0_c512_20k_j3_cmapenc_scanonly_s{seed}`. The final checkpoint and step
    10,000 (described) are exported. Each seed's validation curve is written (aggregates), so an early-stopping read
    can follow from the kept checkpoints without training.

#### Readings (stage 267's, unchanged)

- **Reference: R** (stage 267's exports, seeds 42, 1, 2). Described beside it: E512 (stage 251's exports).
- **Memorisation:** stage 188's measure as stage 267 read it (stage 222's `memorisation.py`, ae0cecd5ed06), each
  512-unit code entering as its top 20 principal components fitted on the training people, so that d* = .027 applies;
  each seed's own part against the other seeds of its own arm. 1,121 training people; 431 new.
- **Seed agreement a:** stage 260 S's top-20 a (stage 222's `seed_stability.py`, daf32adad324): each seed's whole code
  predicts each other seed's top 20 components, K′ over five folds of all 1,552 people, views averaged, the median over
  the six ordered pairs; intervals from 1,000 shared subject resamples.
- **Anatomy M:** stage 187's FreeSurfer readout through stage 251's `anatomy()`: the seeds' median view-averaged
  kernel R², averaged over the measures the image reads (whole table and own parts), on the 272 held-out people;
  intervals from stage 181's shared subject resamples.

#### Rules, H against R (stage 267's words and margins)

- **Rule M (H alone):** **not memorised:** in every seed d < d* (.027); **memorised:** in every seed d ≥ d* and the
  memorised share ≥ .5; **partly:** anything else.
- **Rule B:** Δ_B = R's median drop − H's median drop; margin .08. **less memorisation:** Δ_B ≥ .08; **no
  difference:** |Δ_B| < .08; **more memorisation:** Δ_B ≤ −.08.
- **Rule A (anatomy), each table (whole, own), held out:** Δ_A = M(H) − M(R), paired resamples. **gains anatomy:**
  Δ_A ≥ .03, interval above 0; **costs anatomy:** Δ_A ≤ −.03, interval below 0; **level:** |Δ_A| ≤ .01, interval
  inside ±.03; **unresolved:** anything else.
- **Rule S:** D = a(H) − a(R); margin .03. **agrees more:** D ≥ .03, interval above 0; **agrees less:** D ≤ −.03,
  interval below 0; **no different:** |D| < .03; **unresolved:** anything else.
- **Reading (fixed before results):**
  - **better:** rule A "gains anatomy" on at least one table and "costs anatomy" on neither; rule B not "more
    memorisation"; rule S not "agrees less";
  - **more anatomy, at a cost:** rule A as for "better", but rule B "more memorisation" or rule S "agrees less" (each
    named);
  - **worse:** rule A "costs anatomy" on at least one table and "gains anatomy" on neither;
  - **no better:** rule A "level" on both tables (rules M, B and S named beside it);
  - **unresolved:** anything else (the points named).
- **The answer:**
  - better: **C's extractor improves the spatial encoder on the scan: its finer map holds anatomy that E's encoder
    loses, read end to end;**
  - more anatomy, at a cost: **C's extractor reads more anatomy, at a cost** (named);
  - no better: **C's extractor adds no anatomy over E's encoder on the scan;**
  - worse: **E's encoder reads more anatomy than C's extractor on the scan;**
  - unresolved: **not decided at three seeds.**

#### Gates (if R_R or T fails, nothing is read; if L fails for a seed, that seed is dropped and gate T reapplied)

- **R_R:** R's own-part drops recomputed in this job equal stage 267's (.273788, .309993, .304695), its median top-20 a
  equals stage 267's (.965500), and its held-out M equals stage 267's (.276294 whole, .230751 own), each within .002.
- **A (stage 188's):** ae512's own part (stage 175) drops by d* or more in at most one seed; otherwise rule M reads
  "unresolved".
- **T:** at least two H seeds trained to step 20,000 and exported, every export holding E512's people in E512's order;
  R's three seeds loaded. With two H seeds, the reading says so.
- **L:** for every H seed, the training InfoNCE's 50-step average at step 20,000 is at most half its step-50 value.
- **N (the network):** each H run's log names the hybrid with 465,762 weights per view before the flatten and a
  13,824 → 512 linear map (the job exports nothing otherwise, so gate T covers it), and its export loads every weight
  strictly.

#### Plain explanations, named before the results

- **More compute at the same size.** C's extractor has about as many weights as E's (465,762 against 427,184), but it
  works on 48³ and 24³ grids: 7.8 times the multiply-adds per scan. A gain says "compute on a finer grid, then
  average" helps. It does not single out C's particular layers.
- **Per-scan normalization.** C's extractor normalizes every layer within each scan (GroupNorm); E's has no
  normalization. That removes each scan's overall brightness and contrast at each layer. It could lower memorisation
  (less scan-specific intensity) or lower anatomy. Rules B and M are read beside rule A.
- **Fixed averaging.** The 4 × 4 × 4 average cannot choose which fine positions to keep, while E's last two
  convolutions learn their downsampling. A loss in anatomy would point at the averaging as much as at the layers.
- **The residual blocks start as the identity** (ReZero's scale starts at 0), so early training runs a shallower
  network. Described: H's step 10,000 beside R's.
- **Rerun noise.** On anatomy, an identical rerun (stage 267's K20k against E512) moved held-out M by +.004 (whole)
  and −.001 (own), well inside rule A's margins. On memorisation, it moved the median drop by .083, rule B's margin, so
  rule B's word is weak evidence either way.
- **The code is simply fitted less.** A weaker code memorises less for that reason alone. Rule A reads the anatomy.
  Described: participation ratios; each run's training InfoNCE and top-1 among training and new people.
- **The GPU:** H trains on V100-32GB, as R did. A job on another GPU is described and enters no rule.

#### Described (no rule)

- Every seed's own-part training and new agreement, drop and memorised share; the whole code's and shared part's drops.
- H at step 10,000 against R at step 10,000 (drops, held-out M).
- H against E512 (held-out M, a, drops); R against E512 (it reproduces stage 267's).
- Cross-arm top-20 a, H → R and R → H; participation ratios; validation curves; time per step.

#### Expectation (before any result)

- Rule A level or unresolved on both tables (Δ_A between −.01 and +.03), so "no better" or "unresolved". A gain on one
  table would not surprise me; a cost would.
- Rule M memorised or partly (median drop .20–.40); rule B no difference; rule S no different (a .94–.97).
