### Stage 311: at 1 mm, what fine detail does the contrastive code keep that the autoencoder misses, and where in the brain is it? (no training; claimed 22 Dec 11:43, rules written 22 Dec 11:45, before this stage's code or any of its results; desktop session 0cb0e764, a fork of b0feb7a8)

The user (22 Dec): "i think its also important to make use of the 1mm images to identify features that the autoencoder
might miss but the contrastive model may keep", then "yes, write the rules and run it on the saved codes. see if we have
a matching autoencoder for it as well to compare it to".

- **Why.** Each half of the answer exists, the two together do not.
  - Stage 207 (20 units): the 1 mm contrastive code holds .091 of its variance that the 2 mm contrastive codes lack.
    Most of that has no name.
  - Stage 157 (20 units): the 1 mm autoencoder misses about .12 of the 1 mm contrastive code, no more than at 2 mm.
  - No run asks whether the part that needs 1 mm is also the part the autoencoder misses. Stage 210's notes planned the
    comparison at 64 units; it never ran.
- **Known before these rules:** every result in HANDOFF and the stage notes by 22 Dec 11:40, and this session's trial on
  made-up codes (`trial/split_sim.py`: a planted .02 read .019, nothing planted read .001 to .005, at most .012). No
  1 mm code has been split this way.

#### Is there a matching autoencoder? No

- Searched on 22 Dec 11:40: every `training.json` under the cluster's `out/` with 1 mm scans (edge 192), and every 1 mm
  run folder. The only 1 mm autoencoders are stage 157's (20 units) and stage 180's (64 units), three seeds each.
- Both use their own network (four stride-2 convolutions, flatten, one linear map), see the scan alone, and train without
  shifts or rotations. The 1 mm contrastive code uses the main recipe's network. So they match in width, scans and people,
  not in network.
- **A near match from the other side exists:** R1 (stage 276; stage 290's early-stopped exports, 512 units). It has the
  contrastive loss on the autoencoder's kind of network (with a fifth convolution) and sees the scan alone. It is used
  here as a **bridge** (rule 3).

#### Codes (exports on the cluster; seeds 42, 1 and 2; 1,121 people the models trained on, 431 new)

| name | model | 64 units (main) | 20 units (described) |
|---|---|---|---|
| C1 | contrastive, 1 mm | stage 210 | stage 157 |
| A1 | autoencoder, 1 mm | stage 180 | stage 157 |
| C2 | contrastive, 2 mm | stage 150 (c64) | stage 131 |
| A2 | autoencoder, 2 mm | stage 175 | stage 157 |
| B1 | the bridge: contrastive, 1 mm, the autoencoder's kind of network | stage 290 (512 units) | – |

#### The split

- **Fine detail** here means: content of a 1 mm code that the 2 mm codes do not predict.
- Each unit is standardized on the training people. A share is a share of the code's variance among the 431 new people,
  pooled over its units. T1 and FLAIR codes are read separately and averaged. A number is the median over three seeds.
- For one 1 mm code (say C1, seed s, T1), its partners are always the other two seed numbers, same scan. Four parts, in
  this order, each predicted from what the earlier ones left:
  1. **coarse:** what the 2 mm codes of both models predict.
  2. **both:** what the other model's 1 mm codes add, then what all these other codes add when read together (a second
     look, so that nothing they hold is left over by mistake).
  3. **only:** what the same model's other two 1 mm seeds add. This is fine detail that this model keeps and the other
     does not.
  4. **rest:** what no code predicts. It changes from one training run to the next.
- **Reader:** stage 188's RBF kernel ridge (`shared_part`: its folds, its choice by out-of-fold error), with a wider grid
  (gamma .0156, .0625, .25, 1; penalty .03, .3, 3, 30), because stage 207's real fits all sat at its grid's edge. The
  training people's remainders are out of fold.
- **Intervals:** 1,000 resamples of the 431 new people, predictions fixed, the same resamples everywhere (seed 311).

#### Rules

- **f** is what "only" reads when there is nothing to find: the 95th percentile over the simulation's empty draws, taken
  at the noise level where it is largest. **L** is the larger of .02 and f. Both are written here before the job runs.
- **Rule 1: does the contrastive model keep fine detail the autoencoder misses?** Two conditions.
  - (a) C1's "only" is at least L, and its interval's lower end is above f.
  - (b) It is the model, not the run. Take one seed as the other model and one as the partner: after one autoencoder seed,
    another contrastive seed must add more than it adds after one contrastive seed (the difference's interval is above 0).
  - **Yes:** (a) and (b). **No:** "only" is below L. **Not more than another run would miss:** (a) without (b).
    **Unresolved:** anything else.
- **Rule 2: which model keeps more fine detail of its own?** D = C1's "only" minus A1's "only".
  - **Contrastive:** D ≥ .02 with its interval above 0. **Autoencoder:** D ≤ −.02 with its interval below 0. **About
    the same:** D within ±.02. **Unresolved:** anything else.
- **Rule 3: is it how the model is trained, or its network?** Read only if rule 1 says yes. After "coarse" and "both", C1's
  remainder is predicted from the bridge's other two seeds. ρ is that share divided by C1's "only".
  - **Mostly the training:** ρ ≥ .5, and its interval's lower end is above .2. A contrastive model on the autoencoder's
    kind of network keeps it too.
  - **Mostly the network:** ρ ≤ .2, and its interval's upper end is below .5.
  - **Part, or unresolved:** anything else.
  - "Training" means the loss together with what comes with it (random shifts and rotations, early stopping). The bridge
    is wider (512 units) and has one more convolution. Only a 1 mm autoencoder trained on the same network settles it.
- **Rule 4: is it the scanner?** How much of C1's "only" part is predicted by scanner settings (site, protocols, ADNI
  phase, field strength) and scan sharpness together (new people)? Sharpness is each scan's mean brightness variance
  inside 2 mm blocks, for T1 and FLAIR.
  - **Mostly the scanner:** .5 or more. A "yes" in rule 1 is then not read as anatomy. Below .5: **not mostly the scanner
    we can measure.** Motion and other things of that day can still be in it. Only a second visit can test that.

#### Where it is and what it is (described; labels only score)

- **Directions:** for each 1 mm model and scan, the three seeds' "only" parts side by side; the top three principal
  components (fitted on the training people). How well the three seeds agree on each is reported.
- **Two maps for each direction,** over 2 mm blocks of the 1 mm scans:
  - *brightness:* its correlation with the block's mean, which a 2 mm scan also shows;
  - *fine detail:* its correlation with the spread of brightness inside the block, which only a 1 mm scan shows.
  - Over all 1,552 people, and over the 431 new ones alone.
- **What it looks like:** the average 1 mm scan of the fifth of people highest on the direction and of the lowest fifth
  (about 310 each), cropped around the strongest spot.
- **Names:** each direction's correlations with FreeSurfer's measures and the clinical labels (stage 287's list), and how
  much of the whole part FreeSurfer's table and the scanner settings predict (stage 207's reading).

#### Also described

- The part of "only" that can be read from the other scan (T1 from FLAIR and back).
- The same split at 20 units; the split with the widest 2 mm codes (512 units, stages 175 and 272) added to "coarse"; the
  bridge's own split; what the bridge predicts of A1's "only".

#### The simulation (made-up codes, before the job)

- Stage 207's generator with five kinds of code and three seeds each, at the real sizes (1,121 and 431 people, 64 units;
  the bridge 512). Every code holds one common content through its own curved map, plus its own noise. Always planted, at
  .05 each: detail both 1 mm models hold, detail only the autoencoder holds, and content each model holds at both
  resolutions. Noise at .6, 1.0 and 1.4 times stage 207's.
- **Empty:** no contrastive-only fine detail. Gives f (at least 60 draws in all).
- **Planted** at .02, .03 and .05: how often rule 1(a) finds it. **Gate N:** at .05 it must in at least 80% of draws at
  every noise level. The smallest size found in 80% is reported; a "no" is a "no" only down to that size.
- **Two ways to be fooled** (described): the autoencoder holds the detail through a more curved map, or holds it at a
  fifth of the strength.
- **Bridge:** the bridge holds the planted detail, or does not. Rule 3 must tell the two apart.

#### Gates (if one fails, nothing is read)

- **I:** every export holds the same people in the same order (1,121 / 431), with three seeds; the 1 mm contrastive
  files are the ones stage 210 recorded (62a7462e1162, 81a76ce5dc64, 6a056b98c51f).
- **R:** with stage 207's grid and codes, this reader repeats its six 1 mm added shares within .002.
- **N:** the simulation ran, f and L are written here, and gate N's 80% holds, all before the job is submitted.
- **S:** no subject ID in anything copied back. Per-person codes, scores and scans stay on the cluster.

#### Other explanations, named before the results

1. **A leak.** The reader misses some of what the other codes hold, and the model's own seeds pick it up. f and the
   second look guard against it.
2. **A bent copy.** The autoencoder holds the same detail in a form this reader cannot unbend with 1,121 people.
3. **Held, but faintly.** "Misses" can mean "keeps less of it".
4. **The 1 mm network, not the 1 mm scan.** At 1 mm the network's cells are half as large in mm. The fine-detail maps
   help tell the two apart.
5. **The day of the scan.** T1 and FLAIR come from the same visit. They share head motion, position and scanner. The
   contrastive loss keeps whatever they share.

#### Expectation (before results; low confidence)

- C1's "only" is about .03 (range .01 to .06), and A1's about the same or larger. Rule 2: about the same, or the
  autoencoder.
- The bridge predicts part of it. The scanner is less than half of it. Little of it can be read from the other scan
  (stage 291 found that at 2 mm). The maps are weak (strongest |r| below .3).

#### What this stage does not do

- It trains nothing. The exact match (a 1 mm autoencoder on R1's network, three seeds) would need GPU runs and the
  user's OK.

#### Built and simulated (22 Dec 11:56, before the job and before any real code was read)

- `split311.py` (140fbe7bbb6f): the reader and the split. The reader repeats stage 188's `shared_part` to 1e-9 (a test), with a
  shortcut that avoids refitting every fold. `score311.py` (64412dd4fdd7): the job and the rules. `sim311.py`
  (45427a90ebf4). 12 tests pass on the Mac and the PC, one of them a whole made-up study from files to rules.
- **The simulation** (207 draws, 379 s, on the Mac; `sim.json`, `sim_summary.json`, `sim.log`): **f = 0.0009, L = 0.0200.**
  - **Empty** (72 draws): "only" averages .0002, .0012 and .0009 at noise .6, 1.0 and 1.4; its largest value is .0121. Rule 1
    never says yes.
  - **Planted:** .05 is found in every draw at every noise, so **gate N passes**. .03 is found in every draw at noise .6 and
    1.0, and in 20% at 1.4. .02 is found in 0%, 80% and 0%. "Only" reads about four fifths of a planted .05. So a "no"
    rules out .05 at any noise, and .03 if the real rest is below about .4.
  - **Ways to be fooled:** a bent copy reads .0003, .0104 and .0024: no false yes. Detail the autoencoder holds at a fifth of
    the strength reads .005, .030 and .032: a yes at noise 1.0 and 1.4. **So a "yes" means "misses it, or keeps it much
    more faintly".**
  - **Bridge:** rule 3 reads "mostly the training" in every planted draw where the bridge holds the detail, and "mostly the
    network" in all 15 where it does not.
- The rules above are unchanged. The number of draws a cell (24 empty, 10 planted, 5 for each other world) and which draws
  are also read with rule 1(b) (the first 3 of each) were chosen for speed after a pilot of one draw a cell.
- **Details fixed at 11:59, before the job was submitted** (left open above):
  - The maps cover the 2 mm blocks that lie wholly inside the brain in at least 95% of the first 64 training people's scans
    (T1 and FLAIR averaged). A person counts at a block when at least four of its eight voxels are brain.
  - Rule 4's inputs: the scanner settings as yes/no columns, the two scans' log sharpness, their squares and their product.
    The reader is a ridge fitted on the training people and scored on the new ones.
  - Crops are 64 mm wide.

#### Results (22 Dec 12:04; Run:ai job `burden-s311`, CPU, 249 s; `rules.txt`, `score.json`, `maps.npz`)

Every gate passes (R: stage 207's six shares repeated exactly). Numbers are shares of a code's variance among the 431 new
people, with 95% intervals.

| | 2 mm codes predict | other 1 mm model adds | **only this model** | changes from run to run |
|---|---|---|---|---|
| contrastive, 64 units (C1) | .600 | .000 | **.040 [.038, .042]** | .360 |
| autoencoder, 64 units (A1) | .958 | .000 | **.003 [.003, .004]** | .040 |
| contrastive, 20 units | .781 | .000 | **.040 [.036, .044]** | .179 |
| autoencoder, 20 units | .970 | .000 | **.002 [.002, .002]** | .028 |
| bridge (B1), 512 units | .881 | .000 | **.031 [.030, .033]** | .088 |

- **Rule 1: yes.** C1 keeps .040 (seeds .040, .043, .039). It is the model, not the run: another contrastive seed adds .029
  after one autoencoder seed and .002 after one contrastive seed (difference +.028 [+.026, +.030]).
- **Rule 2: contrastive.** D = +.036 [+.034, +.039]; +.038 at 20 units. The autoencoder's code gains almost nothing from
  1 mm scans: the 2 mm codes already predict 96% of it.
- **Rule 3: mostly the network.** The bridge predicts none of C1's part (ρ = .01).
- **Rule 4: not mostly the scanner we can measure.** Scanner settings and sharpness predict .042 of the part. FreeSurfer's
  table predicts .078.
- **Described:**
  - T1 and FLAIR share much of it: .017 [.015, .020] of the .040 can be read from the other scan (44% [37, 51]).
  - With the 512-unit 2 mm codes added to "coarse", "only" is .038 for C1 and .000 for A1.
  - **The bridge keeps fine detail of its own** (.031; .016 from the other scan), but not C1's. So on both networks the
    contrastive loss came with new content at 1 mm, and the network decided which. This is no rule, and no fair comparison
    with A1: the bridge has 512 units, A1 has 64.
  - **The largest piece** (direction 1: 11% of the part in T1, 12% in FLAIR; the seeds agree at r .87 to .92) follows the
    grain of the white matter, meaning the spread of brightness inside a 2 mm block. It does so in nearly all white matter,
    both sides, cerebellum included (r up to −.29 in T1 and −.31 in FLAIR; −.33 and −.32 in the new people alone). T1's and
    FLAIR's maps match (r .71). Its map for fine detail is 10 to 13 times chance, against 2.5 for brightness.
  - It has no link to age, sex, head size, amyloid or cognition. In T1, the end with more grain has slightly more
    white-matter lesions (|r| .21), a larger white-matter surface (.35) and a larger putamen (.36).
  - The smaller pieces (7 to 10% each) are weaker: 1.8 to 2.6 times chance for brightness and 1.6 to 3.5 for fine detail.
    Only FLAIR's second one leans to fine detail, so the others need not come from the 1 mm scan. T1's second one is
    brainstem brightness, with CSF tau at r −.42 in 76 people: not beyond chance over 662 labels.
- **Against the expectation:** C1's size as expected (.03 expected, .040 found). Wrong on three counts: A1's is far smaller,
  not equal or larger; the bridge predicts none of it, not part; and much of it is shared between the scans, not little.
- **Smaller than stage 207's .091:** this split also takes out what the 2 mm autoencoder holds, and reads with a wider grid.

#### What it means, and what it does not

- 1 mm scans add something real to the contrastive code and almost nothing to this autoencoder. No labels were needed.
- **We do not know what it is.** Such an even pattern over all white matter could be anatomy (tiny vessel spaces) or the
  grain of that day's image (noise, movement). Scanner settings and sharpness do not explain it, but they are coarse
  measures. It should not be called anatomy, or a discovery, until it comes back at a second visit.
- **We do not know that it is the loss.** The networks differ, and the bridge shows that the network matters.
- What would settle them: (1) a 1 mm autoencoder on the bridge's network (512 units, three seeds; GPU); (2) the 1 mm scans
  of the same people's second visits.
- Written after the results: `describe311.py`, `names311.py` and the choice to show direction 1 (`maps_C1_first.png`).
  `figure311.py` was written while the job ran.
- **Added 12:12, after stage 309's result (its rules and job are session b0feb7a8's).**
  - This split takes out what the other codes hold **for the same scan type only**. Stage 309 found at 2 mm that both models
    hold the content both scans show, but the autoencoder spreads it over its T1 and FLAIR codes. So part of C1's .040, and
    above all the .017 read from the other scan, may sit in A1's code for the other scan. Not tested here. It needs the fair
    cut: both scans' codes of the other models taken out together.
  - **All the ways C1 and A1 differ, besides the loss** (from the run files and `train_ae.py`): input (C1: the scan and its
    difference from the average scan; A1: the scan); network (C1 averages its map over the brain, with rectified tails, and
    T1 and FLAIR share the head; A1 flattens its map into one linear map, one network per scan type); moves (C1: up to 6 mm
    and 3 degrees; A1: none); batches (C1: 32 look-alike people; A1: 32 at random); length (C1: 20,000 steps; A1: its best
    validation epoch, 27 to 48, about 1,000 to 1,700 steps). The same: 64 units, the people, the 1 mm scans.
  - B1 and A1 differ in: units (512 and 64), a fifth convolution, moves (up to 3 mm and 3 degrees; none), batches (look-alike;
    random), length (10,000 to 16,000 steps; as above).
