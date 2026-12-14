### Stage 185: feature suppression at 2 mm, or invariance by design? (no training; rules written 11 Dec about 12:50, after stage 181 was read and before this stage's code exists or any of its results; the user asked "what about feature suppression? could that be behind this", then said "yes and run it" to (a): "re-read stage 181 per FreeSurfer measure … plus each code's eigenvalue spectrum at 20, 64 and 512 units")

- **Why.**
  - Stage 181 part B found that at 20 units the objectives read FreeSurfer's table about equally. At 512 units the
    autoencoder reads more (D +.061 whole, +.070 own parts); the contrastive code gains little with width (+.014
    whole). Stage 150 found the 2 mm contrastive code's intrinsic dimension flat at about 15–16 from 32 to 1,024
    units.
  - Two explanations make different predictions about *which* measures the wide autoencoder reads better.
    - **Invariance by design:** the contrastive objective keeps only what both scans share. The autoencoder's lead
      should then sit on measures that one scan shows much more than the other.
    - **Feature suppression or dimensional collapse** (Chen et al. 2021; Jing et al. 2022): InfoNCE learns the
      easiest shared features and stops adding directions. The lead should then also sit on measures both scans
      show, which the contrastive code ought to keep.
- **Readout and codes:** exactly stage 181 part B's.
  - The codes: contrastive and autoencoder at 20, 64 and 512 units, three seeds, plus the 2 mm image.
  - The targets: FreeSurfer's whole table and own parts at k = 5.
  - The readout: K′ cross-fitted over all subjects, five folds (seed 141), resamples seed 181.
  - The readable set: the image reads ≥ .10 in either view.
  - **Replica gate:** every M of stage 181 (whole and own, each model and width) reproduces within .002, or nothing
    else is read.
- **Which scan shows a measure:** the 2 mm image's per-view R² of that measure (cross-fitted, as above), among
  readable measures.
  - **Shared:** both views ≥ .10 and the weaker view at least half the stronger.
  - **One-sided:** the weaker view under half the stronger.
  - A group with fewer than 15 readable measures is not read.
- **Rule U: where is the wide autoencoder's lead?** At 512 units, on whole measures: D_shared and D_one-sided, where
  D is the mean over the group of the autoencoder's minus the contrastive code's per-measure R² (seeds' median, views
  averaged; stage 175's `per_measure`), with paired intervals.
  - **Suppression:** D_shared ≥ .03 with its interval above 0.
  - **By design:** D_shared within ±.01 with its interval within ±.03, and D_one-sided ≥ .03 with its interval above
    0.
  - **Mixed:** otherwise.
  - Described: the same at 64 units and for own parts; the Spearman correlation over readable measures between
    D_512 and the weaker-to-stronger view ratio; the 10 measures with the largest D_512, each with its ratio.
- **Rule Q: does the contrastive spectrum saturate?** Per code and view, on the bank's training subjects, the
  participation ratio of the centred code's covariance eigenvalues, PR = (Σλ)² / Σλ²; seeds' median, views
  averaged.
  - **Saturates:** the contrastive PR at 512 ≤ 1.2 × its PR at 64, while the autoencoder's PR at 512 ≥ 1.5 × its
    PR at 64.
  - **Both grow:** both ratios ≥ 1.5.
  - **Neither:** both ≤ 1.2.
  - **Otherwise:** mixed.
  - Described: the PR of the standardized code, and the number of components for 90% of the variance, at every
    width.
- **What would follow.**
  - Suppression plus saturation makes the contrastive width plateau a property of the objective. That motivates
    stage 181's suggestion (c): a higher temperature, implicit feature modification, or a reconstruction term.
  - "By design" makes it the identifiability theory working as intended.
- **Expectation** (low confidence): U mixed, leaning to suppression, because few FreeSurfer measures are one-sided
  (FreeSurfer is computed from T1, and FLAIR shows anatomy too); the one-sided group may not reach 15. Q saturates.
- **Run.** One Run:ai CPU job, no training. Only aggregates come back: `score.json` (per-measure R² aggregates and
  spectra, no subject rows) and the logs.
- **Built, and submitted 11 Dec 12:56 as `burden-s185`** (Run:ai CPU), under the user's "yes and run it". Files in
  `causal/stage185/`:
  - `suppression.py` (46a63ce81720):
    - `share_groups`, `participation`, `spectra`;
    - `where` (D per group and width, the Spearman correlation, the top 10 readable measures);
    - `score`: stage 181 part B's loop without the top-20 reductions, which do not enter M;
    - `verdict_u`, `verdict_q`, and `rules`, with the replica gate against stage 181's `score.json`.
  - Pinned: stage 181's `recross.py` (857090ee660a) and its modules.
  - `test_suppression.py` (923e97760337): 5 tests pass (the groups, the participation ratio, rules U and Q, the rules
    end to end with the replica gate holding and failing).
  - **A smoke run on stand-ins** (`scratchpad/smoke185.py`) ran score and rules end to end.
  - `job_s185.sh` (2709298cebd5); `submit_s185.sh` (21b081939250), whose checks all passed; `wait_s185.sh`
    (c17d0bb5b2b5, log `causal/stage185/wait.log`).
- **Read 11 Dec 13:08; recorded 13:09.** The replica holds (largest gap .0000).
  - **Rule U: suppression.** At 512 units the autoencoder's lead sits on measures both scans show.
    - 144 shared whole measures: D +.062 [+.054, +.071].
    - 13 one-sided: +.051 [+.038, +.065]. This group is under 15, so "by design" could not have been read anyway.
    - Spearman(D512, view ratio) −.20 (p .006): the lead is somewhat larger on less balanced measures, a minor
      contribution of invariance.
    - 64 units: shared +.023, one-sided +.028. 20 units: +.007, +.009.
    - Own parts (described; 20 shared, 5 one-sided): 512 shared +.078; at 20 units shared +.033 [+.017, +.049] and
      one-sided −.023 [−.037, −.009]. The one-sided group is too small to read.
  - **Rule Q: mixed.** PR 512/64: contrastive 1.31, autoencoder 1.80.
    - **The contrastive code is not collapsed relative to the autoencoder.** Its participation ratio is higher at every
      width: 13.2 / 38.0 / 49.8 against 9.4 / 15.2 / 27.4 (n90 16/35/52 against 13/28/56).
    - It spreads its variance over more directions, but fewer of them carry FreeSurfer's shared anatomy. That is
      suppression in which features it learns, not dimensional collapse.
  - **The measures behind U point to a plain explanation (named after the result; not tested).** The largest D512 on
    whole measures:
    - left and right cerebellar cortex (ST17SV +.20, ST76SV +.18), brainstem (ST1SV +.17), fourth ventricle (ST9SV
      +.11): the posterior fossa, at the bottom edge of the field of view;
    - then left inferior parietal, cuneus, lateral orbitofrontal and pericalcarine (+.11 to +.14).
    - Own parts are the same, plus total grey matter (ST154SV +.18).
    - Stage 150's contrastive recipe trains with `--jitter 3` (6 mm shifts) and 3-degree rotations. Anatomy at the
      crop's edge moves in and out of view between augmented views, so an augmentation-invariant code may discard
      it. That is invariance to the augmentation, not InfoNCE suppression of a shared feature.
    - A second plain explanation: the wide contrastive codes trained a fixed 20,000 steps, while the autoencoders ran
      to patience.
  - **Reading:** the rule says suppression. Which of three it is remains open:
    - InfoNCE suppression;
    - edge-of-field augmentation invariance;
    - under-training at width.
    - The posterior-fossa pattern makes the second the first to test.
