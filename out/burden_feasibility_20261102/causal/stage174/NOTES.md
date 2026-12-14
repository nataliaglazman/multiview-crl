### Stage 174: how well does each code classify diagnosis and MCI conversion, contrastive against autoencoder, at 3, 2 and 1 mm? (no training; rules written 10 Dec about 17:05, before its code ran and before any result; the user asked "have we tested for efficacy in diagnosis prediction?", then chose "a and b")

- **Why.** Diagnosis has only been read as a regression target (CN 0, MCI 1, AD 2), in stages 142, 144 and 157. At
  3 mm the contrastive code read it at R² .20 against the autoencoders' .13 and .16, and added +.045 [+.008, +.080] to
  the 64³ autoencoder. At 2 and 1 mm the added value is about +.01. Classification itself (AUC) has never been
  measured, nor against a clinical baseline.
- **Labels.**
  - Diagnosis at the scan: the manifest's group, as stage 142 (`added_value.clinical`).
  - Conversion: stage 147's `prognosis_data` on stage 146's tables. An MCI subject at the scan is a **converter** if
    dementia is diagnosed within 3 years, and **stable** if followed at least 3 years without it. Others are left out.
- **Four tasks.** CN against AD; CN against MCI; MCI against AD; MCI converters against stable MCI.
- **Representations,** each model's two views side by side:
  - **3 mm:** stage 90 C's contrastive seeds 42, 1 and 2, each cut to 14 components, against the 64³ autoencoder
    seeds 42, 1 and 2 (stages 120 and 148).
  - **2 mm:** stage 131's 20-unit contrastive seeds against stage 157's 20-unit autoencoder seeds 42, 1 and 2.
  - **1 mm:** the contrastive seeds exported by stage 157 (1 and 2 now; 42 when it is done) against stage 157's 1 mm
    20-unit autoencoder seeds 42, 1 and 2. This is provisional until three contrastive seeds exist.
  - **References** (described):
    - FreeSurfer's seven anchors (stage 105's, icv-adjusted, with icv);
    - age and sex;
    - each resolution's 64 image PCA scores (3 mm and 2 mm).
- **Classifier.** L2 logistic regression on standardized features. The penalty is chosen by inner 5-fold CV on AUC
  (`LogisticRegressionCV`, 10 values).
  - Cross-fitted over every subject of the task: 5 stratified folds, seed 174.
  - AUC is computed on the pooled out-of-fold scores.
  - 1,000 bootstrap resamples of subjects, the same for every representation, so each difference is paired.
  - Balanced accuracy at 0.5 is described.
  - A task is read only with at least 40 subjects in each class.
- **Rule X, per task and resolution.** ΔAUC = the contrastive seeds' median AUC − the autoencoder seeds' median AUC.
  - **Contrastive classifies better:** ΔAUC ≥ .03 with its interval above 0.
  - **The autoencoder classifies better:** ΔAUC ≤ −.03 with its interval below 0.
  - **Level:** |ΔAUC| ≤ .01 with its interval within ±.03.
  - Otherwise unresolved.
- **The stage's answer X:**
  - "the contrastive code classifies better" if some task does so at some resolution and none goes the other way;
  - the reverse likewise;
  - "level" if every readable task is level at every resolution;
  - otherwise "mixed or unresolved".
- **Described:**
  - each code's AUC against FreeSurfer's anchors and against age and sex;
  - each view alone;
  - the 1 mm − 2 mm and 2 mm − 3 mm differences for each model.
- **Expectation** (written before any result; confidence low):
  - CN against AD level at every resolution, with AUC about .85–.90 for both models and near the anchors.
  - CN against MCI: contrastive slightly better at 3 mm (stage 142's hint), level at 2 and 1 mm.
  - Conversion: unresolved, because the classes are small.
  - X: mixed or unresolved.
- **Run.** One Run:ai CPU job. Only aggregates come back (`score.json` and the log), each checked for anything shaped
  like a subject ID. It needs the user's OK, given by "let's do a and b".
- **Built, and submitted 10 Dec 17:12 as `burden-s174`** (Run:ai CPU), under "let's do a and b". Files in
  `causal/stage174/`:
  - `diagnosis.py` (f8d68219d7dd): the labels, the cross-fitted logistic regression, AUC with paired resamples,
    rule X, the references and the rules. It pins stage 147's `leftover_tests.py` (for `prognosis_data`) and stage
    144's modules.
  - `test_diagnosis.py` (b975f402f7e1): 4 tests pass.
    - The four tasks' labels, including conversion within 3 years: a later converter counts as stable, and too
      short a follow-up is left out.
    - AUC equals sklearn's, with ties.
    - A separating code beats noise, and rule X reads it.
    - The verdicts and the rules end to end, with the provisional 1 mm line.
  - `job_s174.sh` (dd6ec903947f); `submit_s174.sh` (da114de068c8), whose checks all passed (two 1 mm contrastive
    exports, so 1 mm is provisional); `wait_s174.sh` (84ebc64e1b18, log `causal/stage174/wait.log`).
- **Read 10 Dec 17:20** (`causal/stage174/rules.txt`, `rules.json`, `score.json`). No subject IDs in any copied file.
  - Subjects: CN against AD 906 (134 AD); CN against MCI 1,278 (506 MCI); MCI against AD 640; conversion 101 (23
    converters, under 40, so **not read**).
  - **X: mixed or unresolved.** AUC, contrastive median against autoencoder median:
    - **CN against AD:**
      - 3 mm: .748 against .797, ΔAUC −.049 [−.077, −.006]: **the autoencoder classifies better**;
      - 2 mm: .811 against .818: unresolved;
      - 1 mm: .843 against .807, +.036 [+.008, +.067]: **contrastive better** (provisional, seeds 1 and 2).
    - **CN against MCI:**
      - 3 mm: .630 against .641: unresolved;
      - 2 mm: .661 against .653: level;
      - 1 mm: .668 against .636, +.033 [+.012, +.056]: **contrastive better** (provisional).
    - **MCI against AD:** unresolved at every resolution (1 mm +.025 [−.014, +.064]).
  - **References.**
    - FreeSurfer's seven anchors beat every code on CN against AD (.918) and MCI against AD (.813). On CN against MCI
      they are .662, close to the codes.
    - Age and sex: .51–.59. The images' 64 components: .82 (CN against AD) and .63–.65 elsewhere.
  - **The pattern.** The contrastive codes rise with resolution (CN against AD .75, .81, .84), while the autoencoders
    stay flat (.80, .82, .81). This is the same pattern as stage 173's WMH.
    - At 3 mm the contrastive code is cut to 14 components to match the autoencoder; at full width it is not read.
    - Each view alone shows the same pattern (1 mm: T1 .84 against .78, FLAIR .85 against .80).
  - **Against the expectation:**
    - CN against AD: expected level everywhere; wrong (the autoencoder is ahead at 3 mm, contrastive at 1 mm).
    - CN against MCI: expected contrastive at 3 mm; wrong (it is ahead at 1 mm instead).
    - Conversion: too few converters to read. X: mixed, as expected.
- **10 Dec about 19:25: independent review of `diagnosis.py`** (a separate agent, read-only, given the code and these
  rules, not the conclusions).
  - **Found correct:**
    - the labels (CN 0, MCI 1, AD 2 in `added_value`; 772 + 506 + 134 = 1,412, stage 142's subjects);
    - alignment and identical folds and resamples across representations;
    - no leakage;
    - AUC and its resamples against sklearn, including ties;
    - X's thresholds.
  - Every verdict reproduces from `score.json`.
  - **A flaw in this rule, which changes the numbers.** AUC is computed on the pooled out-of-fold scores, but each
    fold fits its own `LogisticRegressionCV` (its own penalty), so the folds' scores are on different scales.
    - On simulated data with these settings, pooling lowered AUC by 0 to .04 against the folds' mean AUC, by an
      amount that differs by representation.
    - That is on the scale of X's .03, so **X's verdicts here are not reliable as they stand.**
    - The fix: rank the scores within each fold before pooling (or average the per-fold AUCs).
  - **Overstated in the reading above:**
    - "FreeSurfer's anchors beat every code" compared AUCs on different subjects: the anchors were scored only on
      subjects with all seven, unpaired, from the raw anchors.
    - The resolution "pattern" has no interval. The spec's described 1 mm − 2 mm and 2 mm − 3 mm differences were
      not computed, and the 3 mm step also changes the contrastive width (14 components against 20 units).
  - **Label caveats:**
    - The three diagnosis tasks use the manifest's group, which may be the enrolment group rather than the
      diagnosis at the banked visit. It is the same for both models.
    - Conversion counts a subject first diagnosed with dementia after 3 years as stable, even if their last
      dementia-free visit came before 3 years. Conversion was not read.
  - **Minor:**
    - Balanced accuracy at a 0 threshold is uninformative (exactly .5 for several representations); ignore it.
    - The inner CV is not shuffled.
