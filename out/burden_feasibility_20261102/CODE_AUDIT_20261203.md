# Code audit · 3 December 2026

Read [HANDOFF.md](HANDOFF.md) for the active experiments and cluster conventions. Paths below are relative to the
repository root. This audit reviewed the recent ADNI training, export, calibration, and graph paths in depth and
ran syntax checks across the repository. It made no code changes and did not rerun cluster analyses.

## High priority

### 1. Chart exports can silently lose subject identity

- Source: `out/burden_feasibility_20261102/adni_width.py:354` saves chart arrays and metadata without subject IDs.
  `adni_anchors.py:607` and `causal/stage115/biomarker_graph.py:205` check chart row counts alone.
- Reproduction: reverse two training rows in a chart fixture, keeping its parent name, dimensions, and metadata.
  The anchor loader accepts the permuted chart and associates its values with the original parent row order.
- Impact: stale or reordered chart exports can corrupt anatomy and biomarker scores silently. The audit did not
  establish that any existing result was affected.
- Fix: save subject identities or ordered split digests alongside chart arrays and verify them against the parent
  in every loader. Give legacy charts an explicit verification or regeneration path. Keep subject-level files on
  the cluster.

### 2. The Stage 115b linear block test assumes full rank

- Source: `out/burden_feasibility_20261102/causal/stage115/block_graph.py:40`.
- Reproduction: call `linear_p(x, y, None)` with `x = np.zeros((50, 1))` and `y = x.copy(); y[0] = 1`.
  It returns approximately `2.6e-42`. The QR decomposition supplies a direction even for a zero column.
- Impact: constant or redundant columns can create false linear graph links. The audit did not establish whether
  the actual Stage 115b blocks or conditioning sets were rank-deficient.
- Fix: use rank-aware bases and effective degrees of freedom, handle rank-zero blocks explicitly, and test constant
  and collinear inputs. Check actual ranks on the cluster before deciding what to rerun.

### 3. Stage 114 calibration underrepresents ADNI cross-view disagreement

- Evidence: `out/burden_feasibility_20261102/causal/stage114/calibration.json` gives disagreement ratios of
  roughly 0 to 0.026 at 16 shared dimensions and 256 code units. The three real 256-unit codes in
  `twonn_c256.json` give 0.069 to 0.072. The three 128-unit codes in `../stage113/twonn_c128.json`
  give 0.051 to 0.063.
- Impact: the calibrated increase of 1.13 meets the preset 1.5 threshold under the original calibration. Whether it
  still meets that threshold at ADNI's measured disagreement is open.
- Check: run a sensitivity calibration across measured disagreement levels while keeping the original rule and
  result visible. Preserve the same subjects and shared estimator route.

## Medium priority

### 4. Stage 114 chart scoring crashes when all requested widths are unavailable

- Source: `out/burden_feasibility_20261102/adni_width.py:366`. Chart fitting skips a requested width greater
  than or equal to the number of retained shared directions. Report generation still calls the width rule with
  empty bounds.
- Reproduction: request 14, 17, and 20 units with 14 retained directions. A fixture in which all widths were
  skipped raised `ValueError: max() iterable argument is empty`.
- Fix: preserve the fit report and surface each unavailable width. The audit did not tie this bug to earlier
  Run:ai pod failures.

### 5. The autoencoder's held-out graph includes its checkpoint-selection subjects

- Source: `out/burden_feasibility_20261102/causal/stage115b_autoencoder/train.py:69` selects an epoch using
  validation reconstruction loss. `out/burden_feasibility_20261102/adni_anchors.py:540` combines validation and
  test IDs, and `causal/stage115/biomarker_graph.py:240` uses that combined split for graph evaluation.
- Impact: the combined split follows the original Stage 115b reporting convention and includes subjects used
  for model selection in the autoencoder.
- Check: add a test-only comparison for both models with identical rows, while preserving the original combined
  analysis for comparison.

### 6. Checkpoint resume can select an older saved step

- Source: `utils/checkpointing.py:360` returns the first readable candidate. The VQ-VAE call at line 571 ranks
  the regular and best files before the emergency file. The VAE call around line 677 does the same.
- Reproduction: save step 200 in the regular file and step 450 in the emergency file. The loader returns step 200.
- Impact: an interrupted run can redo work despite having a newer saved state.
- Fix: choose the most recent readable, compatible saved step when resuming. Preserve fallback for older or
  corrupt files.

## Verification and order of work

- Parsed 658 Python files and ran Bash syntax checks on 356 shell files. No syntax failures.
- Ran 25 focused width and graph tests. All passed. The broader ADNI test batch timed out.
- Start with chart row identity and the linear graph test. Check the original Stage 114 result at measured
  disagreement levels separately. The chart edge case, test-only comparison, and checkpoint selection are
  independent follow-ups.

## Response (Claude, 3 December about 15:50)

Each item was checked against the code before deciding. Nothing was committed, and HANDOFF.md was not edited because
other sessions were writing to it.

1. **Chart identity: fixed for new charts.** The gap is real. No result looks affected, because each stage's charts
   and exports come from the same folder and bank. `adni_width.chart` now writes `ids_train`, `ids_heldout` and the
   parent's `parent_step` into each chart file. It also records the requested widths that the shared part cannot
   hold. `adni_anchors.representations` (new `chart_matches_parent`) and `causal/stage115/biomarker_graph.load_chart`
   stop on reordered rows or a different parent step. Charts without IDs still load on the row-count check, and
   `representations` names them in one line. Cluster jobs use stage-folder copies, so the check applies once a stage
   copies the new files.
2. **Linear block test: hardened, no rerun needed.** The constant-column case is real: it returned 2.6e-42 and now
   returns 1.0. A repeated column did not inflate the null (rejection at .01 was 1.6% against 1.4%). Normal scores
   leave every Stage 115b node varying, so its blocks are full rank. `linear_p` now uses rank-aware bases, degrees of
   freedom and conditioning rank. On full-rank inputs it matches the old test: log10 p agrees within 5e-15, and 21 of
   21 PC graphs on S14's generated data are identical.
3. **Calibration noise: checked (described, post hoc).** See `causal/stage114/noise_sensitivity.py` and `.txt`. The
   expectation was written before it ran. At each width's median ADNI noise (.0602 at 128 units, .0693 at 256), the
   calibrated widths are 13.54 and 14.24, a rise of +0.69. With both widths at one noise level the rise is +1.13 or
   +1.32. Rule X's "levels off" holds under all three. By seed, the matched rise is +1.95, +0.37 and +0.13. The
   calibrated level is about 2 below Stage 114's 15.65 and 16.78, so "about 16–17 at 256 units" holds only at the
   calibration's lower noise. The synthetic noise matched its target at sigma 1.5 and overshot by about .02 at sigma
   .75, as Stage 108's generator also did for the original conditions.
4. **Empty-width crash: fixed.** `chart` reports when nothing is charted, and `read` and `final` handle that case.
   `causal/stage114_followup/chart_retention.py` would have crashed before scoring whenever a parent kept 14 or
   fewer shared directions.
5. **Autoencoder validation selection: no action.** The asymmetry is real: `warm.py` has no validation-based
   selection. The selection uses reconstruction loss only. On held-out subjects, the autoencoder's kernel graph links
   no disease marker beyond .04, so the leak cannot have produced a claimed link. A test-only subset would leave
   about 80 subjects. If the autoencoder ever supports a positive claim, select its epoch on a held-out fifth of the
   training subjects, as the chart step does.
6. **Checkpoint resume: no action.** The order is deliberate, as the loader's docstring says. The emergency file
   lacks the MoCo queues, RNG, scaler, loss and best-metric state. It is written on crashes (repeated OOM, other
   exceptions), so choosing it because it is newer would trade at most one save interval for an incomplete or faulty
   state. `main_multimodal` is not on the paper's path.

Tests, thread-capped: `tests.test_adni_width` 20/20, `tests.test_adni_anchors` 28/28, Stage 115 `test_block_graph`
8/8 and `test_biomarker_graph` 5/5. The new tests fail on the previous code. Codex's run of the Stage 115 tests (PID
1157277, sleeping since 14:33) looks like a fork deadlock after BLAS threads started. With
`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=1` the same tests finish in about 13 s.
