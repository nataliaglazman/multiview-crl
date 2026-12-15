# Stage 213: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 213: on ADNI, does a two-view InfoNCE code learned for each of stage 212's 256 boxes (each box's T1 against the same person's FLAIR) read the medial temporal and deep grey own parts better than the box's own T1 components? (training: three GPU jobs, then one CPU job; rules written 14 Dec 23:11, before any of its code and before any result; the user asked "why don't we just follow the theory and learn the representation per parcel?", then said "With infonce")

- **Why.**
  - Stage 212: plain T1 through 256 boxes reads MTL .094 and DGM .136, with the box chosen on training folds. That
    is the anatomical masks' level (.083, .137). No network is trained there, only a PCA per box and a kernel ridge.
  - The paper's theory: a two-view contrastive code identifies what both views share. In a box, T1 and FLAIR share
    the box's anatomy; what only one scan shows (its contrast, its noise) is dropped.
  - Two reasons the code could read more than the PCA:
    - the PCA keeps variation that only one scan shows;
    - a fixed box holds slightly different tissue in each head, and a code trained with shifts tolerates that (stage
      166's synthetic test: the code lost .11 under held-out shifts, the components .29).
  - Stage 179 trained parcel codes with 16 parcels: about the same as the components (median +.03). But 16 parcels
    are too coarse to see these structures at all (T1 reads .07 and .03 there), so it could not test MTL or DGM.
  - Plain explanations for a failure, named before any result:
    - too few subjects per box: 1,121 training scans. Stage 199's network memorised at this size, and claim T2 says
      the entropy step can fail with finite data;
    - the scanner is shared by a session's T1 and FLAIR, so it is content to the loss and may take units from the
      anatomy (stage 179's named risk).
- **The code.**
  - **Boxes:** stage 212's GEO256 (that job's `adni/stage212/parcels212.npz`).
  - **Input**, per box and view: a 24³ window (48 mm) centred on the box in `adni/bank_n4_96` (stage 131's 2 mm
    bank). Voxels outside the box are set to 0, and the box's mask is a second channel. The boxes span at most 17
    voxels per axis, so the window holds the box under the largest shift. *Withdrawn by amendment A1 (14 Dec 23:14, before any result): the window is 26³ (52 mm); 24³ would cut one voxel of some boxes at the largest shift.*
  - **Encoder:** one small 3D CNN per view (T1, FLAIR), shared by all 256 boxes: four convolutions (16, 32, 64 and 64
    channels; the last three with stride 2; group norm). Then a head shared by the two views, which also takes a
    learned embedding of the box (32 numbers): 32 units per box.
  - **Loss: the recipe's InfoNCE** (`warm.py`'s, concentration 0): each view's code standardized over the batch,
    cosine similarity, temperature 0.1, the other view's other subjects as negatives, both directions summed. Per box,
    the negatives are the same box in the batch's other subjects; no term crosses boxes. The step's loss is the mean
    over its boxes.
  - **Each step:** 16 boxes drawn at random and 64 training subjects. Each view's window is shifted by up to 3 voxels
    per axis, independently per view (the recipe's jitter of 3); no rotation.
  - **Training:** 20,000 steps; Adam at 1e-4 and gradient clipping at 2.0 (the recipe's). No code batches (plain
    InfoNCE, the user's choice).
  - **Seeds** 42, 1 and 2. Each run's network before training is kept as its random-weight twin.
  - Training uses the bank's training split only (1,121 subjects). The val split's loss and cross-view top-1 are
    recorded every 1,000 steps, beside the training batch's (memorisation, described).
  - **Export:** every bank subject's 256 box codes from each view, unshifted. They stay on the cluster.
- **Readout:** stage 212's, exactly.
  - Each box's T1-view code (32 units) goes through the fast readout (equal to crop_gate's `kernel_r2`), with stage
    156's subjects and own parts and the same five folds.
  - The box is chosen on training folds among the 256, as stage 212's family read.
- **Checks (the scoring stops if any fails):**
  - stage 156's subjects and targets rebuild exactly;
  - **the bar recomputes:** the boxes' T1 components reproduce stage 212's GEO256 reads within .002 (all 256 boxes;
    VENT, MTL and DGM; raw and own);
  - each export holds every bank subject, and every code is finite;
  - **the code sees the scans:** in every seed, the code's chosen read of VENT's raw measures is at least .30 (the T1
    components read .64).
- **Rule R213** (MTL and DGM own parts; in each seed, the code's chosen read against the T1 components' chosen read,
  on the same subjects and folds):
  - a seed **beats** the components on a group when its read is at least .02 higher and the 95% interval of the
    difference (1,000 subject resamples, paired) lies above zero;
  - a seed is **worse** when it reads at least .02 lower and the interval lies below zero;
  - **verdict per group:** "the learned box codes read more than the box's T1 components" when 2 or 3 seeds beat;
    "less" when 2 or 3 seeds are worse; otherwise "no different".
- **Noise, before the rules.**
  - Paired differences at n = 1,019 had 95% intervals about ±.016 wide (stages 211 and 212).
  - The code and the components are chosen the same way (training folds, 256 boxes), so neither is favoured by the
    choice.
  - Own parts are built on the readout's folds (stage 208), so absolute reads are a few hundredths low; the
    comparison is like for like.
- **Described:**
  - the FLAIR-view code and the mean of the two views' codes;
  - the random-weight twins;
  - the anatomical masks (.083, .137);
  - the acquisition read from each code (stage 156's acquisition one-hots), since the scanner is shared content;
  - each run's loss and top-1 curves, training batch against the val split;
  - which box each fold chose, with its overlap with the MT, DG and V crops, and every box's reads.
- **What follows.**
  - **More:** the theory's construction reads regional anatomy beyond the intensities. Next, the user decides
    (rules first): the box codes beside the whole-brain code, and a label-free width per box.
  - **No different:** with 1,121 subjects per box, two-view training matches a PCA of the box but adds nothing. The
    paper states this beside claim T2, and the box's components stay the label-free bar.
  - **Less:** training loses regional anatomy, as the whole-brain codes do (a diagnosis result).
- **Run.** Three Run:ai GPU jobs (any GPU; about an hour each, measured on the PC first), then one CPU scoring job, all
  submitted only with the user's OK. Only `score.json`, `rules.txt` and the logs come back, each checked for a subject
  ID.

#### Amendment A1 (14 Dec 23:14, before any code ran on ADNI and before any result)

- **The window is 26³ (52 mm), not 24³.** Measured on stage 212's GEO256 map while building: a box reaches up to 9
  voxels from its rounded centre on each side. With shifts of up to 3 voxels the window must cover 12 voxels on each
  side, and 24³ covers 12 below the centre and only 11 above. 26³ covers 13 and 12. Nothing else changes.

#### Stage 213 built and stand-in tested (14 Dec 23:30, this session; not submitted: needs the user's OK)

- **Files:** `box_infonce.py` (eddcafc22b87; training and export), `score213.py` (916e6d4ef767), their tests
  `test_box_infonce.py` (cfed1e913e41) and `test_score213.py` (597e78b43edd), `job_train213.sh` (779d3926ae43),
  `job_score213.sh` (30dab588708e), `submit_s213.sh` (80d68342f77b), `wait_s213.sh` (6710eabbdfce).
  `stage212_score.json` is a byte-for-byte copy of stage 212's aggregate report.
- **`test_box_infonce.log` passes** (the PC's GPU):
  - each window equals a direct cut under shifts and at the grid's edge, with other boxes zeroed;
  - the loss equals `warm.py`'s `hard_negative_infonce` at concentration 0, box by box (largest difference 3e-17);
  - a step back-propagated in 1, 2 or 4 parts gives the same loss and gradient (relative difference 7e-7);
  - **toy bank** (four boxes, each holding one latent both views show): the val split's cross-view top-1 rises from
    .01 to .20 (chance .016). Each box's latent is read from its trained T1 code on held-out subjects at R² .94–.97,
    against .17 or less from the random-weight twin.
- **`test_score213.log` passes:** R213's verdicts on either side of .02; end to end on stage 197's stand-ins (the bar
  recomputes stage 212's reads exactly); the checks bite (a moved stage 212 read, a non-finite code, subjects out of
  order).
- **Measured on the PC's RTX 3090 at the real size** (random volumes in place of scans, the real box map):
  - 0.158 s per step, about 53 minutes per seed;
  - peak GPU memory 10.2 GB with the training and val images held, so a 16 GB V100 is enough.
- **Implementation choices the rules do not fix** (no rule changes):
  - training runs in float16 autocast with cuDNN's fastest algorithms, so runs are not bit-for-bit repeatable. In
    float32 with deterministic algorithms a step took 0.42–1.7 s, 3 to 11 times longer;
  - records and the export run in float32 with TF32 off;
  - each step's 16 boxes are back-propagated in two parts with their gradients summed, which is the same step (each
    box's InfoNCE involves only that box, and group norm keeps no batch statistics).

#### Stage 213 submitted (14 Dec 23:32, this session; the user chose "Check and submit")

- The read-only checks passed (dry run, then again before copying). Copied with checksums into the cluster's
  `stage213/`: `box_infonce.py`, `score213.py`, the two job scripts and `stage212_score.json`. No ADNI data moved.
- Submitted 23:32 as `burden-s213-s42`, `-s1` and `-s2` (one GPU each, any type). `wait_s213.sh` polls every 5
  minutes, submits `burden-s213-score` (CPU) once all three are DONE, and copies back `score.json`, `rules.txt` and
  the four logs, each checked for a subject ID.

#### Stage 213 read (15 Dec 02:01; seeds trained 23:32–01:36 on V100s, scored 01:40–01:59)

- **Checks passed:**
  - subjects rebuilt; the boxes' T1 components reproduce stage 212's reads exactly (largest difference 0);
  - all six exports hold every bank subject and are finite;
  - the trained T1 codes read VENT's raw measures at .66 in every seed (need .30);
  - no subject ID in `score.json`, `rules.txt` or the four logs.
- **R213: MTL: no different; DGM: less.** Own parts, the box chosen on training folds among the 256:

  | Seed | MTL code | gain over components | DGM code | gain over components |
  |---|---|---|---|---|
  | 42 | .085 | −.010 [−.028, +.009] | .072 | −.064 [−.083, −.044] |
  | 1 | .086 | −.008 [−.026, +.011] | .068 | −.068 [−.092, −.045] |
  | 2 | .081 | −.014 [−.032, +.005] | .057 | −.079 [−.098, −.059] |

  The boxes' T1 components read MTL .094 and DGM .136; the anatomical masks .083 and .137.
- **The same boxes win.** MTL chose box 214 (left hippocampus and amygdala) in every fold of every seed, as the
  components did. DGM chose box 121 (right putamen) or its left twin 028.
- **Training matters.** The random-weight twins read MTL .010–.025 and DGM .044–.058, so training adds about .07 for
  MTL and .01–.03 for DGM.
- **Described:**
  - **VENT's own part reads more from the codes than from the components:** .205–.210 against .168. Raw measures:
    the codes read VENT .66 (components .64) and MTL .28–.29 (.25), but DGM only .25–.28 (.35).
  - The FLAIR-view codes read less than the T1-view codes (MTL .053–.058, DGM .034–.038). The mean of the two views
    falls in between.
  - **Acquisition at the chosen boxes:** the codes read .044–.054, the components .029–.039. The codes carry a little
    more scanner, as the shared-scanner risk predicted.
  - **No memorisation:** final cross-view top-1 among 64 subjects is .74–.75 on the val split and .66–.72 on fixed
    training subjects (chance .016).
- **A plain explanation for the deep-grey loss, named after the result and not tested:** InfoNCE keeps what both
  scans show. The putamen and pallidum stand out by grey–white contrast on T1, which is weak on FLAIR. The ventricles
  are CSF, dark on both scans; the hippocampus is bounded by CSF in the temporal horn. That ordering (VENT gains, MTL
  matches, DGM loses) is what keeping only the shared content would predict.
- **What follows (the rules):**
  - MTL "no different": with 1,121 subjects per box, two-view training matches a PCA of the box but adds nothing.
  - DGM "less": training loses regional anatomy, here the anatomy that only one scan shows. A diagnosis result.
  - The boxes' T1 components stay the label-free bar for both.
