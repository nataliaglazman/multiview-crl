# Stage 268. Do three E512 seeds together predict more anatomy than one?

Rules written 19 Dec 2026, 08:54 GMT, before scoring. The user asked to run comparison 2 at
10,000 and 20,000 steps and approved one CPU job. No training. Prior results known include
stage 251's single-seed scores and stage 240's gain of about .03 for 20-unit codes.

## Comparison

- Freeze stage 251's 2 mm E512 exports at each step, seeds 42, 1, 2. Run the same analysis twice.
  Keep T1 and FLAIR separate. Never join steps or mix views.
- Single is the stage 251 baseline. Average the two views' R² for each measure and each seed,
  take the median across the three seeds per measure, then average the measures.
- Joined uses the three codes side by side (1,536 features per view), standardized per column
  on the 1,121 training people, as for stage 240's J. Fit one readout per view. Also report
  the three single-seed means individually.
- Width check only. Project the joined code onto 512 principal components fitted separately
  per view on the encoder training people. Report its difference from single too. Keep the
  full joined code as primary even if the reduced one reads better.
- Use stage 240's core and stage 187's original readout. FreeSurfer measurements come from
  the same 982 people. Predict each person from the other four folds. Score only the 272
  people unseen by the encoder. Use the image's original R² ≥ .10 in either view across all
  rows to define the same 192 whole measures and 37 residuals. Residuals remove the first
  five patterns of variation in the FreeSurfer table fitted on the training people.
- Checks before interpretation. Require all six exports with matching IDs and row order
  including the bank, disjoint splits, finite codes of the expected sizes, 710 / 272
  readout rows and the two measure counts. Reproduce stage 251's four single scores
  (.2363 / .1893 and .2276 / .1874) within .0005. Stop on a failed check.

## Reading

For each checkpoint and table report joined minus single and a paired 95% percentile interval
over 1,000 resamples of the 272 people (seed 181), recomputing the median in each resample.
Stage 240's .010 is a practical reporting threshold here. A gain needs at least +.010 with the
interval above zero. A loss needs at most −.010 with the interval below zero. Otherwise report
a small change when the whole interval lies within ±.010, and unresolved in other cases.
A consistent benefit requires a gain on both tables at both steps. Also describe the joined
10k minus joined 20k difference. These are pointwise intervals conditional on these trained
seeds and fitted predictions. They cannot identify the cause of a gain or the effect on
memorisation. Stage 240's simulated null at width 20 does not calibrate a test at 512.

Expectation, low confidence. Small positive gains, possibly below .010, because E512 already
predicts much of another seed's leading variation. The added columns could also hurt.
All individual data and predictions stay on the cluster. Only summary scores return.

## Build

At 08:56 the five stage tests and twelve tests for core240 passed on local stand-ins.
All six export headers match the requested steps and sizes. The research PC reserved 268
because another session had claimed 267 there. From the repo root on that PC, run
`DRY=1 bash out/burden_feasibility_20261102/causal/stage268/submit_s268.sh` before submission.
The same 17 tests passed on the research PC. The dry run and submission checked the
readout modules against the cluster, all input paths and the job name. Submitted as
`burden-s268` at 08:57:50 GMT (score268.py 3bf214dd3bcd, job_s268.sh d64d2bac2db6).
After the job, `collect_s268.sh` checks the two aggregate files and regenerates the
report from the scores. No individual records or model parameters are transferred.

## Results, 19 Dec 09:01 GMT

The cluster wrote DONE at 09:00:19. All six exports matched the bank. Both measure counts,
the 710 / 272 split and all four single-seed scores reproduced within tolerance. Only the
aggregate score.json and rules.txt came back. Their checksums match the PC's copies. Both
the PC and local reader regenerated the report exactly.

| Checkpoint | FreeSurfer targets | Single R² | Joined R² | Paired gain [95% interval] | Joined, reduced to 512 R² |
|---|---|---:|---:|---:|---:|
| 10k | Whole | .23632 | .24925 | +.01293 [.00718, .01801] | .14285 |
| 10k | Residual | .18930 | .20255 | +.01324 [.00812, .02111] | .13938 |
| 20k | Whole | .22764 | .24170 | +.01406 [.00613, .02271] | .14372 |
| 20k | Residual | .18744 | .20130 | +.01385 [.00742, .02010] | .13579 |

**Consistent gain.** Joining the seeds cleared .010 in all four comparisons, with each
interval above zero. The gains exceeded the low expectation. In each case the joined score
also exceeded each individual seed's mean. The intervals include gains smaller than .010.

The joined 10k score was higher than 20k by .00755 [.00101, .01427] on the whole table and
.00125 [−.00657, .00920] on residuals. For anatomy prediction I would use all three at 10k.
The difference between checkpoints is small. The width check fell below single on both
tables at both steps. It tested one particular compression and its effect on the readout,
so it does not establish that every 512-dimensional representation would lose the benefit.

The scores measure prediction with the three trained runs. They do not distinguish noise
averaging from extra information, establish scanner independence or test memorisation.

At 09:02 the Run:ai workload showed Failed with a cluster connection warning. Its only
pod, burden-s268-jrsz6 on dgx1-c, showed Succeeded at 09:00:19. The scorer and job
both logged completion, the DONE file exists, and both cluster files matched the PC
and local checksums. No resubmission. SHA-256 prefixes for score.json and rules.txt
are e14a58d3aeb2 and 93ac57a5a6ee.
