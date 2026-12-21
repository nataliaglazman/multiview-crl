# Stage 292 — Does combining the models improve prediction?

Rules fixed 21 Dec 2026 before any new scores. Experiment 2 requested with experiment 1.
Use the same saved codes and people as stage 291. Stage 281 found six features readable
only from R by its threshold and one only from A. Stage 287 found differences both ways.
Neither shows whether combining the models helps more than combining training seeds.

## Five comparisons at 512 columns

R is the scan-only contrastive model at its validation stop, A the autoencoder. Keep
each single code unchanged. For a pair, standardise and take the first 256 principal
components separately from each code, per scan, on the 1,121 training people alone.
Join the two blocks within the same scan. This gives each partner equal space and
avoids one code dominating a joint compression. Check rank and width.

* R and A each have three runs (seeds 42, 1, 2).
* RR and AA each use the three unordered pairs of distinct seeds.
* RA uses all six pairs with different seed numbers, so each seed occurs equally
  often and every pair in every group uses two different seeds.

Use stage 281's wide reader and its identical five folds for every input. Clinical
targets are adjusted for acquisition inside each fit, including tracer where applicable.
FreeSurfer gives whole measures and the same measures after removing the first five
training components of the table (own parts). As in 281 the reader cross-fits over
all labelled people and R² is scored on encoder-held-out people only. Require at
least 100 labelled people including at least 50 held out for clinical measures.

For each of 661 features average the T1 and FLAIR R² within a run or pair, then take
the median across runs or pairs in each group. Retain each view, run and family.
Resample held-out people 1,000 times, paired across groups and both FreeSurfer tables
(stage 281 seeds 181 for FreeSurfer, 281 for clinical groups). Recompute medians
on each draw. Intervals cover people conditional on these fits, not new training seeds.

## Rules

Primary score M is the equally weighted mean over all 253 whole and 253 own-part
FreeSurfer scores, including weak measures. This avoids selecting features by these results.
Report both tables separately. This differs from the older image-readable subset.
For each control R, A, RR, AA report M(RA) minus M(control) and its 95% percentile
interval. Define gain as M(RA) minus the best of the four means, taking the maximum
again within every resample. The .01 R² margin is a practical choice.

* Complementary for anatomy if gain ≥ .01, its interval is above zero, and RA beats
  the strongest control on at least four of its six individual pairs (pair's mean
  over features versus the best control group mean).
* No useful gain at this margin if the upper bound is below .01. If below zero
  report worse as well. Otherwise unresolved.
* Report the gap against the better single and against the better same-model pair
  separately. Beating singles alone cannot establish complementarity.

Secondary, descriptive only. For every feature report RA minus each control and
the gain over the best control, with paired intervals. Flag candidates if RA ≥ .10,
gain ≥ .05 with lower bound above zero and at least four pairs beat the best control.
These 661 comparisons are exploratory, without a claim of individual discoveries.
Report family means and counts. No cherry-picking labels for the primary test.
Compression can discard information. A negative result only concerns this width and reader.

## Gates and expectation

Use stage 291's input and privacy checks, identical 661 targets and splits, finite scores,
correct pair counts, 512 columns. Reproduce the stage 281 wide reader's held-out means
on its image-readable subset (192 whole, 37 own), R .285 / .233 and A .247 / .189 within
.002. Recover the subset through 281's old-grid image read. Check synthetic complementary
and redundant inputs, paired uncertainty and refusal on failed references. Stop on gate
failure. No encoder training and only aggregate reports leave the cluster.

Expect RA to beat A, possibly R, with no clear .01 gain over RR. A gain limited to
some families would still guide further work, without changing the main verdict.

Implementation detail before scoring. A bootstrap sample can make a rare clinical
outcome constant. Exclude such draws jointly across controls for that feature, report
the valid count and suppress its interval and flag if fewer than 950 of 1,000 remain.
All primary draws and observed scores must be finite. A view score is the median of
that view's runs. Run scores are averages over views. All intervals are percentile 95%.

## Built 21 Dec 2026, local checks only

Five tests pass, including the real wide reader on small simulated codes with
complementary or redundant signals, pair counts and widths, selecting the best
control afresh in each resample, invalid draws, and refusal on a bad reference.
The simulation substitutes the real-data reference check only for the positive runs.

The first local environment (HCD_env) warned during matrix multiplication despite
finite results. Both suites passed again in adni-analysis with RuntimeWarnings
treated as errors. No ADNI data read or jobs submitted. The shared launcher and
input code are in stage291. It checks the cluster copies used for stage 287,
including that job's version of score287.py before its figure edits.

From the repository root, the offline check is

```bash
PY=/opt/miniconda3/envs/adni-analysis/bin/python bash out/burden_feasibility_20261102/causal/stage291/run.sh 292 check
```

On the research PC, after approval, submit one CPU job. The launcher uses the
PC's monai_env by default. Once the job succeeds, collect its aggregate report.

```bash
bash out/burden_feasibility_20261102/causal/stage291/run.sh 292 submit
bash out/burden_feasibility_20261102/causal/stage291/run.sh 292 collect
```

The collector checks DONE, the digest, feature count and absence of subject IDs.
Only score.json comes back to causal/stage292. The report includes the verdict,
scores, uncertainty and individual feature summaries. No subject-level arrays,
fitted models or logs come back. The two jobs are independent.

The stage 291 full-size synthetic check also constructed all 18 inputs here
at 512 columns. The wide prediction test used small simulated inputs. Full-scale
prediction and the real reference checks await the cluster run.

21 Dec 12:53. Mac draft 291 assigned PC stage 292 before deployment because PC stage 290 was taken. No rule or random seed changed. Both submissions authorised.

## Submitted, 21 Dec 12:55

All five tests passed on the PC. Run:ai accepted burden-s292, one CPU job.
The pod started and the pinned modules passed their checks. Results pending.
