# Stage 122: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 6468–6544 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 122: on real scans, is the method's chart a better adjustment set than a reconstruction code of the same width? (no training; rules written 4 Dec about 11:30, before its code ran and before any result; the user asked "how can we compare the contrastive vs autoencoder codes in a causal sense for the paper?", then "let's start with 2")

- **Why.** Stage 112b showed that adjusting for ADNI's contrastive codes removes simulated confounding through
  anatomy, against their untrained twins. The paper needs the comparison with a standard alternative: a reconstruction
  code of the same width. Stage 120's 64³ autoencoder (14 units, converged) is that code. The stage 115b follow-up's
  16³ autoencoder is described beside it.
- **Design:** stage 112b's benchmark, unchanged.
  - `adni_confounding.py` and `adni_anchors.py` are the PC's copies, pinned by checksum. `confounding_ae.py` only adds
    the autoencoders' adjustment sets.
  - The same subjects, covariates, anatomy and tasks (G and the five O tasks), 20 seeds, AIPW with 5 folds and the rbf
    learner (linear described).
  - The share of confounding removed: 1 − bias / bias of W alone.
  - The adjustment sets are stage 112b's: W alone, the anchors, each pick's code, twin and chart, and the image's 64
    PCA scores. Added, per view: the 64³ autoencoder's 14-unit code and its untrained version; the 16³ autoencoder's
    and its untrained version.
- **Main subset:** the held-out subjects, as in 112b. All subjects are described.
- **The comparison:** the method's 14-unit chart (from the 20-unit pick, s42; stage 112b's `20/chart`) against the
  64³ autoencoder's 14-unit code.
- **Calibration,** as in 112b: a task where the anchors remove less than .80 is reported and left out of the rules.
- **Rule A, general anatomy (task G).** Per view, d = share(chart) − share(64³ autoencoder).
  - **d ≥ .10 in both views: the chart is the better adjustment set for general anatomy.**
  - **d ≤ 0 in both views: no advantage; the reconstruction code adjusts as well or better.**
  - Otherwise unresolved.
- **Rule B, single structures (the calibrated O tasks).** Count the cells (structure and view; up to 10) where
  d ≥ .10.
  - 75% or more: works; the chart is the better adjustment set for single structures.
  - 50% or fewer: fails.
  - Otherwise unresolved.
- **Described only:**
  - every set's share in every task (held-out and all subjects; rbf and linear);
  - the 16³ autoencoder beside the 64³;
  - each autoencoder against its untrained version;
  - the 20-unit code and the image's PCA scores;
  - whether stage 112b's sets reproduce its shares (same code, subjects and seeds).
- **Expectation** (confidence moderate):
  - Rule A fails or is unresolved. A full-resolution reconstruction keeps the brain's and ventricles' size, which
    carry much of G's confounding. The image's 64 PCA scores already removed as much as the codes or more (stage
    112b: .78 / .89 against .38–.63).
  - Rule B fails. Single structures are noisy at this size (112b's twins swung from −.94 to 1.83), and the chart's
    edge where it had one, the ventricles, should be shared by the autoencoder.
- **Run:** one CPU-only Run:ai job, `burden-s122-adjust` (32 cores). No training. Only `score.json` (aggregates)
  comes back, checked for subject IDs.
- **Files** (`causal/stage122/`): `confounding_ae.py`, `summary.py`, `job.sh`, `submit.sh`, `fetch.sh` and tests.
- **Ready, 4 Dec about 11:31; not submitted.**
  - `adni_anchors.py` (committed in 0965ed0, da8b2c4ebbc8) and `adni_confounding.py` (committed in 9f8a919,
    d63605f56b51) are the versions stage 112b ran; provenance corrected at multiview-crl-e0's note, about 11:35. The working tree's `adni_anchors.py` carries another session's uncommitted
    addition (`chart_matches_parent`, 3 Dec), which changes no score but is not what 112b ran (multiview-crl-e0's
    note).
  - `confounding_ae.py` 3f94cfd0fb43 (its docstring's provenance line corrected), `summary.py` b33024b5a506,
    `job.sh` f4db9142cfb7.
  - `test_stage122.py` passes (3 tests) on toy subjects in ADNI's layout:
    - the 22 adjustment sets include both autoencoders' codes and untrained versions per view;
    - a name clash is refused;
    - the rules' thresholds behave as written.
  - The user runs `submit.sh`. It makes the read-only checks itself and stops on any failure.
- **Submitted by the user, 4 Dec about 11:45; read 11:51** (`causal/stage122/out/summary.txt`, `score.json`). The job
  ran 11:46:58–11:48:07. **Rule A is unresolved; rule B fails.**
  - **It is an exact replica:** stage 112b's sets reproduce its 396 shares to 0.0000. Every task is calibrated (the
    anchors remove .83–1.36).
  - **Rule A (task G, held-out, rbf):** the chart removes .25 / .49, the 64³ autoencoder .47 / .44, so d = −.22 /
    +.05. In T1 the autoencoder removes more; in FLAIR the chart does, by less than .10.
  - **Rule B:** 2 of 10 cells reach d ≥ .10 (thickness and wmh in FLAIR), so it fails. Ventricle in FLAIR is .0999.
  - Described:
    - Every trained code beats its untrained version on G, reconstruction as well as contrastive. Held-out:
      autoencoders .47 / .44 (64³) and .51 / .30 (16³), their untrained versions .23 / −.01 and .13 / .04; the
      20-unit code .38 / .63 and its twin −.12 / −.06.
    - On all 826 subjects (less noise) every trained code removes about the same: G .33–.37, ventricle .50–.56, in both
      views, the contrastive codes, the charts and both autoencoders alike. The image's 64 PCA scores remove as much
      or more (G .35 / .43; held-out .78 / .89).
    - The held-out differences between codes are within this sample's noise (the 20-unit twin swings from −.47 to
      1.83 across tasks).
  - **Expectation** (A fails or unresolved; B fails): right.
  - **Reading.** On real scans this benchmark does not separate contrastive from reconstruction codes. Any trained
    image code of this width adjusts for the coarse anatomy that drives the simulated confounding (brain and
    ventricle size), and the image's own principal components do as well. The case for the contrastive code has to
    rest on what the synthetic bank can measure: identification and style (stage 123).

