# Stage 120: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 6302–6405 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 120: does a full-resolution reconstruction baseline link the biomarkers as the method's chart does? (rules written 4 Dec about 10:00, before its code ran and before any result; the user asked "why are the inputs so low res??", then said "yes let's that" to retraining the baseline on the full 64³ scans)

- **Why.** The stage 115b follow-up compared the method's 14-unit chart with a 14-unit autoencoder in stage 115b's
  biomarker graph.
  - That autoencoder saw each scan averaged to 16³: cells of 4 × 4 × 4 bank voxels, about 12 mm. The chart comes from
    an encoder that sees the full 64³ scan.
  - Its validation loss was still falling when training stopped (best epochs 93 and 98 of 100).
  - So the comparison is unfair to the autoencoder in resolution, and perhaps in training. Under the kernel test the
    chart's one clear edge over it is MMSE (.60 / .94 against .16 / .04, all subjects), which resolution could
    explain. The follow-up's reading, that a linear-test NfL link is not specific to contrastive training, rests on
    the same baseline.
- **The baseline:** `causal/stage120/train.py`, the follow-up's design at full resolution.
  - Input: each view's 64³ scan from `adni/bank_n4_64` as stored (one channel, z-scored inside the brain, 0 outside),
    with no pooling. The same train, validation and test splits.
  - Network: four stride-2 3D convolutions (1 → 16 → 32 → 64 → 64 channels, 64³ → 4³) with GELU, then a linear map to
    14 values. The decoder mirrors it.
  - The follow-up's loss (squared error weighted 1.1 inside the brain and .1 outside, averaged within each subject),
    AdamW at 1e-3, batches of 32, seed 42, one network per view.
  - Trained until the validation loss stops falling: at most 1,000 epochs, stopping once 50 epochs bring no new low.
    The checkpoint with the lowest validation loss is kept.
  - The untrained control is the same network at its starting weights, as before.
  - The codes are exported in the follow-up's format, so its `compare.py` runs on them unchanged.
- **The comparison:** the follow-up's `compare.py`, read-only and unchanged. It is stage 115b's block graph on the same
  cohort (`compare.py` checks the counts against 115b's), 50 subsamples, the kernel and linear tests, plain and with
  background knowledge, against the same 14-unit chart (the 20-unit seed-42 pick) and its untrained control.
- **Link frequency f:** the share of the 50 subsamples in which the image block is adjacent to the variable (stage
  115b's measure).
- **Precondition C, training converged:** in each view training stops on the 50-epoch rule before the 1,000-epoch cap.
  If a view reaches the cap, rules M and L are still read but flagged "not converged".
- **Rule M, MMSE under the kernel test** (all subjects, background knowledge on). Per view, d = f(chart) − f(the 64³
  autoencoder).
  - **d ≥ .30 in both views: the chart's MMSE link survives a full-resolution baseline.**
  - **d ≤ .10 in both views: the edge was resolution:** a full-resolution reconstruction links MMSE as often.
  - Otherwise unresolved. Against the 16³ baseline d was .44 / .90.
- **Rule L, NfL under the linear test** (all subjects, background knowledge on). The follow-up's reading that a linear
  NfL link is not specific to contrastive training:
  - **stands** if the 64³ autoencoder or its untrained control links NfL at f ≥ .40 in either view;
  - **loses this baseline's support** if both stay at f ≤ .20 in both views;
  - otherwise unresolved. With the 16³ baseline: trained .06 / 1.00, untrained .48 / .42.
- **Described only:**
  - every link frequency (both tests, both versions, all and held-out subjects), beside the 16³ baseline's;
  - each view's training curve, best epoch and validation loss;
  - reconstruction R² inside the brain on held-out subjects, at 64³ and with the output averaged to 16³ (comparable
    with the 16³ baseline's medians, .86 / .82);
  - the follow-up's figure for the new autoencoder: three held-out subjects' middle slices, scan and reconstruction.
    These are per-subject slices with no IDs, of the kind the user allowed back for the autoencoder on 4 Dec. They are
    dropped if the user says so before submitting.
- **Expectation** (confidence low):
  - C holds, with best epochs between about 100 and 400.
  - M is unresolved, leaning to "the edge was resolution". A full-resolution reconstruction keeps ventricle and
    hippocampal size, which track MMSE, so its MMSE link should rise to .4–.8 in at least one view.
  - L stands: the 16³ untrained encoder already linked NfL at .48 / .42.
  - Reconstruction R² at 64³ about .7–.85; averaged to 16³, above the 16³ baseline's .86 / .82.
- **Run:** one Run:ai A100 job, `burden-s120-ae64`, with 32 CPU cores for the graph tests: training, then `compare.py`,
  then the figure. Expected 1–2 hours. Only aggregates come back (`graphs.csv`, `training.json`, `summary.json`), each
  checked for subject IDs, plus the figure's slices (`images.npz`).
- **Files** (`causal/stage120/`): `train.py`, `job.sh`, `submit.sh`, `fetch.sh`, `summary.py` and their tests. The
  figure uses `causal/stage115b_autoencoder_images/render.py` and `plot.py`, generalized to either grid.
- **Ready, 4 Dec about 10:20** (first written as "about 10:45", a wrong clock reading; corrected at 10:24).
  - `test_stage120.py` passes (7 tests) on stand-in volumes:
    - the export matches the follow-up's `train.py` key for key and shape for shape;
    - the untrained codes are the seeded starting network's;
    - early stopping stops 50 epochs (in the test, 3) after the last new low, and otherwise at the cap;
    - `summary.py` applies C, M and L as written.
  - `test_render.py` passes for both grids (16³ and 64³).
  - A 30-epoch stand-in run of the 64³ network drew its figure.
  - Files: `train.py` aca825732bfd, `job.sh` 301f5a648aa6, `render.py` b53d13a05813. The 16³ baseline's table is
    copied in as `reference/ae16_graphs.csv` (5344792ad5c2; no subject IDs).
  - The permission classifier blocked this session's read-only cluster checks (`DRY=1 submit.sh`). `submit.sh` makes
    them itself and stops on any failure; the user runs it.
- **Submitted by the user, 4 Dec about 10:23** (`submit.sh`, whose checks passed before it submits). `fetch.sh` has
  been polling since 10:23 (`causal/stage120/fetch.log`). It writes `out/summary.txt` and the figures when the job is
  done.
- **Read 4 Dec 10:44** (`causal/stage120/out/summary.txt`, figures in `out/images/`). Training took about 10:24–10:31,
  then the comparison and the figure; Run:ai showed "Failed" at 10:34 while the job ran, as before. **C holds; rule M
  is unresolved; rule L stands.**
  - **C:** both views stopped on the 50-epoch rule. Best epochs 33 (T1) and 32 (FLAIR), after 83 and 82 epochs;
    validation loss .248 / .302.
  - **Rule M (MMSE, kernel test, all subjects):** the 64³ autoencoder links MMSE .96 / .12, the chart .60 / .94, so
    d = −.36 / .82: unresolved, split by view.
    - In T1 a full-resolution reconstruction links MMSE more often than the chart.
    - In FLAIR it links MMSE far less often, but there the chart's own untrained control links it as often (.98).
  - **Rule L (NfL, linear test, all subjects): stands.** The 64³ autoencoder links NfL .64 / 1.00, against the
    chart's .18 / .02. Its untrained version links it .00 / .00.
  - Described:
    - Kernel test, all subjects: among the disease markers the 64³ autoencoder links only NfL (.00 / .30).
      p-tau217 and Aβ42/40 link to no representation.
    - Held-out subjects, kernel test: no representation links any disease marker above .02, or MMSE at all. The 64³
      autoencoder links age 1.00 / 1.00 (the chart .96 / .84).
    - Its untrained version links education at .98 in FLAIR (kernel test); the 16³ untrained one does not.
    - Reconstruction on held-out subjects (median R² inside the brain): .69 / .62 at 64³ and .76 / .71 averaged to
      16³. That is below the 16³ baseline's .86 / .82 on its own grid.
    - The figure: the rebuilt scans keep the ventricles' size and shape (the large-ventricle subject's too), the
      midline and the grey–white contrast. The sulci are smoothed away.
  - **Expectation:**
    - C right, but the best epochs were 32–33, not 100–400: the larger network overfits after about 30 epochs.
    - M right that it is unresolved, but it splits by view rather than leaning one way.
    - L right, through the trained network rather than the untrained one.
    - Reconstruction wrong: averaged to 16³ it is below the 16³ baseline, not above.
  - **Reading.** With a full-resolution baseline that has converged, the biomarker graph still gives no evidence for
    the method. A standard autoencoder links MMSE in T1 more often than the chart does, and NfL under the linear test.
    The chart's FLAIR MMSE link is matched by its untrained control. The stage 115b follow-up's conclusion stands,
    now without the resolution caveat.

