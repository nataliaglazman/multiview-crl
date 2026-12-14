### Stage 173: do the new ADNI labels show a factor one objective keeps and the other drops, and do they name the contrastive-only content? (no training; rules written 10 Dec about 12:50, before its code ran and before any result; the user downloaded the tables after the 7 Dec proposal, then said "pull it to the pc and use it"; the job needs the user's OK)

- **Why.**
  - A4 says no *measured* ADNI factor is kept by one objective and dropped by the other.
  - A3e's contrastive-only content is unnamed. Its T1 maps lie in deep white matter (stage 143).
  - FreeSurfer's table measures white matter only crudely, as T1 hypointensity volume. The new tables measure it
    directly: lesion volume on FLAIR (UC Davis) and microstructure on DTI. They add vascular risk and amyloid PET.
  - On the synthetic bank the autoencoder drops lesion burden (B1–B3). UC Davis WMH volume is its real counterpart.
- **The tables** (the user's downloads of 7 and 10 Dec, on the PC in `new_data/`, excluded from git; copied to the
  cluster's `adni/stage173/tables/` at about 12:45, every sha256 equal):
  - `UCD_WMH_07Dec2026.csv` b9fc8f383c5c;
  - `DTIROI_MEAN_10Dec2026.csv` 9b6dba623982;
  - `UCBERKELEY_AMY_6MM_10Dec2026.csv` 177e839ba3cd;
  - `VITALS_10Dec2026.csv` 4d469f46290f;
  - `MODHACH_10Dec2026.csv` f509ba690f30;
  - `MEDHIST_10Dec2026.csv` a606ae9de41b.
- **Matching to each subject's scan.** Stage 105's `anchors.csv` gives each subject's dates and FLAIR image ID. The
  coverage counts below were made before this rule with no values seen, on the head node; they printed counts only.
  - **WMH:** only the row computed on the subject's own FLAIR (`IMAGEUID` = the FLAIR image ID, without its "I"), and
    not `BAD FLAIR`. 1,417 of the 1,552 subjects.
  - **DTI:** `STATUS` complete; `QC` not severe, failed, incomplete, field of view or misregistration; the nearest
    `EXAMDATE` within 30 days. 1,237 subjects.
  - **Amyloid PET:** the nearest `SCANDATE` within 365 days, with a Centiloid. 1,143 subjects (872 within 90 days).
  - **Vital signs:** the nearest visit within 90 days that has the measure.
    - Systolic BP: 1,445 subjects.
    - BMI: weight in lb (unit 1) or kg (2), height in inches (1) or cm (2), kept only from 15 to 60. 1,183 subjects.
  - **Hachinski:** the nearest record within 365 days, 541 subjects; described only.
  - **Medical history:** 170 subjects within 10 years, all from ADNI1, 2 or GO; described only.
- **Targets.** Six are read by the rules:
  1. `wmh_ucd`: log(TOTAL_WMH + 0.1 mL), adjusted for icv (stage 105's adjustment: a line fitted on the training
     subjects);
  2. `fa`: FA_FULLWM;
  3. `md`: MD_FULLWM;
  4. `centiloid`;
  5. `sbp`: systolic blood pressure;
  6. `bmi`.
  - **Primary form: each target adjusted for acquisition.** It is residualized, out of fold, on stage 125's one-hot
    acquisition table: site, T1 and FLAIR protocol family, ADNI4 protocol, phase and field strength. For
    `centiloid` the PET tracer is added. So a code cannot "keep" a factor through the scanner alone.
  - The unadjusted form is described.
  - Described targets:
    - the Hachinski score, diastolic BP and pulse;
    - AD_FULLWM and RD_FULLWM, and FA and MD per JHU tract (the 48 lateralized and midline labels);
    - amyloid status;
    - from medical history: cardiovascular, endocrine, smoking and alcohol.
- **Representations.** Nothing is trained; all exist on the cluster.
  - **2 mm** (matched width and seeds on both sides): stage 131's 20-unit contrastive seeds 42, 1 and 2 against stage
    157 step 2's 20-unit autoencoder seeds 42, 1 and 2.
  - **3 mm:** stage 90 C's 20-unit contrastive seeds 42, 1 and 2, each cut to 14 principal components (the
    autoencoders' width), against the 64³ autoencoder seeds 42 (stage 120), 1 and 2 (stage 148).
    - Described: the full 20-unit codes and the 16³ autoencoder.
  - Described references:
    - each bank's 64 image PCA scores per view;
    - FreeSurfer's whole table (stage 138's, standardized), as anatomy.
  - Described, if stage 157 step 4's seeds exist when the job runs: the 1 mm contrastive seeds against the 1 mm
    20-unit autoencoder seeds.
- **Readout.** Stage 105's kernel readout (`adni_anchors.predict`), per view, cross-fitted over every bank subject
  that has the target.
  - Five folds over those subjects (stage 141's `fold_list`); the acquisition adjustment is fitted on the same folds.
  - Pooled R² over all subjects.
  - 1,000 bootstrap resamples of subjects, the same for every representation, so each difference has a paired
    interval.
- **Rule F: is a measured factor kept by one objective and dropped by the other?**
  - Per target, view and resolution, Δ = the contrastive seeds' median R² − the autoencoder seeds' median R².
    - **Contrastive keeps more:** Δ ≥ .05 with its interval above 0.
    - **The autoencoder keeps more:** Δ ≤ −.05 with its interval below 0.
    - **Level:** |Δ| ≤ .02 with its interval within ±.05.
    - Otherwise unresolved.
  - **Readable:** a target is read at a resolution only if some representation there (a code, an autoencoder or the
    image) reaches R² ≥ .05 in some view. Otherwise it is "unreadable at this resolution" and takes no verdict.
  - **A target's verdict at a resolution:**
    - one side keeps more if it does in at least one view and the other side does in neither;
    - level if it is level in both views;
    - otherwise unresolved.
  - **Dropped:** one side keeps more, and the other side's R² in that view is at most half the keeping side's.
  - **The stage's answer F:**
    - **"kept by one, dropped by the other"** if any rule target is dropped at either resolution, naming the target
      and the side;
    - **"none"** if no rule target has a side that keeps more at either resolution;
    - otherwise **"partly"** (one side keeps more, but nothing is dropped).
- **Rule L: do the new labels name the contrastive-only content?**
  - Stage 143's construction at 3 mm, unchanged: Y seed 42, E the 64³ and 16³ autoencoders, partners seeds 1 and 2.
    Its top three directions per view are read by stage 143's five families plus a sixth, "white matter and
    vascular": the six rule targets, acquisition-adjusted, on the subjects that have all six.
  - Stage 143's `read_families` and `name_of` are used unchanged, with the sixth family's R² taken as its gain over
    anatomy, as for scan statistics and geometry.
  - **Named by the new labels** if the first direction is named "white matter and vascular" in both views.
  - **Partly** if it is named so in one view, or in direction 2 or 3, or appears in a "shared" or "weakly named"
    reading.
  - **Not named** otherwise.
  - Described: the same for stage 154's autoencoder left-over (R̂_A1).
- **Described: the direct tests.** Stage 148's C147 and A1 arms under the strong base with acquisition, with the six
  rule targets: partial R², 2,000 permutations, Benjamini–Hochberg over the six within each arm. The 7 Dec Cox caveat
  does not apply, since there are no survival targets here.
- **Replicas** (otherwise rule L and the direct tests are not read):
  - stage 143's content shares at 3 mm, within .005;
  - stage 148's C147 leak (.422), within .005.
  - Rule F's readout is new, so its replica is a test: on stand-ins with a planted factor, F finds it, finds it
    dropped, and calls noise level.
- **Expectation** (written before any result; confidence low):
  - `wmh_ucd`: level, or the autoencoder keeps more in the FLAIR view. This is unlike the synthetic bank, because
    ADNI's lesions are large and bright on FLAIR.
  - `fa` and `md`: level.
  - `centiloid`, `sbp` and `bmi`: unreadable, or level under .10. The scans are skull-stripped.
  - F: none. L: not named; the new family stays under .10.
- **Run.** One Run:ai CPU job (16–32 cores, 64–128 GB). It reads the tables, codes and banks where they are on the
  cluster. Only aggregates come back (`score.json` and the logs), each checked for anything shaped like a subject ID.
  The job needs the user's OK.
- **Built 10 Dec about 16:35, and submitted 16:37 as `burden-s173`** (Run:ai CPU), after the user chose "Build
  and run" for these rules. Files in `causal/stage173/`:
  - `new_labels.py` (44c450facc6a): the matching, the cross-fitted readout with the acquisition adjustment fitted
    inside each fold, rule F, rule L (stage 143's `build`, `label_families`, `read_families` and `name_of`, the sixth
    family added to its family lists), the direct tests (stage 148's `arm_content` and `arm_tests` with the six
    targets), the replicas and the rules.
    - Pinned copies, unchanged: stage 144's ten modules, stage 148's `swap_tests.py`, `leftover_tests.py` and
      `more_labels.py`, stage 154's `both_views.py` and `measure_names.json`.
    - The kernel readout chooses its setting per target column (`adni_anchors.predict`), so reading targets
      together changes nothing.
  - `test_new_labels.py` (abc00036a835): 7 tests pass, on stand-in tables and codes.
    - Matching: WMH only on the subject's own FLAIR, the icv line fitted on training subjects, DTI QC and its 30-day
      window, the nearest amyloid scan within a year and its tracer, BMI units and range, Hachinski and medical
      history.
    - A planted factor that one code holds is read as "contrastive keeps more" and dropped.
    - Noise is unreadable.
    - A site-only target is read through the site when unadjusted (R² > .8) but unreadable once adjusted; the
      adjustment removes the site inside each fold.
    - The verdict logic for F and L.
    - The sixth family names a direction it carries.
    - The rules end to end; a leak off by .008 stops L ("not read").
  - `job_s173.sh` (4f6b9fda3e27); `submit_s173.sh` (b6a0cfec891d), whose checks all passed (the tables' sha256 on
    the cluster, every input, the replicas' sources, the tests); `wait_s173.sh` (635fb4c05da0, PID 1259285, log
    `causal/stage173/wait.log`).
- **Read 10 Dec 17:07** (`causal/stage173/rules.txt`, `rules.json`, `score.json`). The job ran 16:38 to about 17:05.
  No subject IDs are in any copied file.
  - Subjects: wmh_ucd 1,367 (own FLAIR, with icv and acquisition); fa and md 1,237; centiloid 1,143 (FBP 578, FBB
    502, NAV 63); sbp 1,445; bmi 1,171.
  - **Replicas hold:** stage 143's shares (difference .0000) and stage 148's C147 leak (.0000).
  - **F: partly. UC Davis WMH volume at 2 mm: the contrastive code keeps more, not dropped.**
    - T1: contrastive .208 against the autoencoder's .150, Δ +.057 [+.026, +.091].
    - FLAIR: .211 against .169, Δ +.042 [+.013, +.084].
    - At 3 mm (14 components against the 64³ autoencoders) it is unresolved (+.022, +.014).
  - **The other rule targets.**
    - fa: unresolved at 2 and 3 mm (|Δ| ≤ .03).
    - md: level at 2 mm, unresolved at 3 mm (the autoencoder −.03).
    - sbp and bmi: unreadable at both resolutions. centiloid: unresolved at 2 mm, unreadable at 3 mm (R² ≤ .06
      everywhere).
  - **Described.**
    - **WMH at 1 mm** (contrastive seeds 1 and 2, provisional, against the autoencoder seeds 42, 1 and 2):
      contrastive .32 / .33 against the autoencoder's .15 / .14 (T1 / FLAIR). Δ +.170 [+.136, +.206] and +.191
      [+.157, +.227], with the autoencoder at half or less.
    - The autoencoders read WMH at .14–.17 at both 2 and 1 mm. The contrastive seeds read it at .19–.26 at 2 mm and
      .26–.39 at 1 mm.
    - The 2 mm image reads it at .17 in T1 and .46 in FLAIR. The T1 contrastive code reads more than the T1 image's
      components do.
    - 3 mm at full width (20 units): +.036, +.038. The 16³ autoencoder reads WMH better in FLAIR (Δ −.122).
    - FA at 1 mm: +.045 in T1. MD at 1 mm: +.025 and +.034.
    - Per-tract FA and MD at 2 mm: median Δ +.001 (−.045 to +.058). Hachinski, diastolic BP, pulse, amyloid status
      and medical history are near 0 for both models.
  - **L: not named.** The sixth family adds ≤ .01 to every direction of the contrastive content, on 707 subjects. The
    autoencoder's left-over stays named by geometry.
  - **Direct tests** (described):
    - C147: no association with any of the six (q ≥ .09).
    - A1, the autoencoder's left-over (geometry, stage 154): wmh_ucd, fa, md and bmi are associated (q .002–.003,
      partial R² .02–.04).
  - **Against the expectation:**
    - wmh_ucd: expected level or the autoencoder ahead; **wrong**, the contrastive code keeps more.
    - fa and md as expected (level or near it). centiloid, sbp and bmi unreadable, as expected.
    - F: expected "none"; it is "partly".
    - L: not named, as expected.
  - **Reading.**
    - FLAIR lesion load is the first measured ADNI factor that one objective keeps better than the other. It is the
      real counterpart of the synthetic burden. It is not dropped at 2 mm.
    - The resolution trend (flat for the autoencoder, rising for the contrastive code) matches stage 157's post-hoc
      look at FreeSurfer's T1 hypointensity.
    - The confirmation is stage 157's three-seed reading at 1 mm, once seed 42 is done.
- **10 Dec about 19:25: independent review of `new_labels.py`** (a separate agent, read-only, given the code and these
  rules, not the conclusions).
  - **Found correct:**
    - subject alignment, fold and resample pairing, and no leakage (the acquisition adjustment is fitted in each
      fold);
    - pooled R² and its resamples (checked numerically);
    - the matching against these rules (WMH on the subject's own FLAIR only, DTI QC and window, BMI units);
    - F's thresholds and aggregation.
  - Every verdict in `rules.txt` reproduces from `score.json`.
  - **Not done, against these rules:** the described FreeSurfer whole-table reference was never read as a
    representation.
  - **Caveats:**
    - The intervals resample subjects only, not seeds. Per seed, WMH at 2 and 1 mm has every contrastive seed above
      every autoencoder seed in both views, adjusted and unadjusted.
    - The readout is cross-fitted over all 1,552 subjects, including the 1,121 the encoders trained on (the same
      for both models).
    - 140 subjects have T1 and FLAIR more than 30 days apart; the label is matched on the FLAIR date.
    - The direct test of centiloid has no tracer term.
  - **Not raised by the review, and the main open check:** each per-view autoencoder sees one scan (stage 154's
    confound). WMH must also be compared with both models given both scans.
