# Stage 389. Can combining runs widen the contrastive lead?

## Rules written 28 Dec 2026 before any new score

A code is the list of numbers an encoder gives one scan. Across training runs, the
contrastive encoder sometimes loses different factors. The autoencoder often loses
the same one. Can we keep the information from any of three runs? A second question
is whether we can do that at the original width. A previous merge predicted the other
view through a new narrow network and lost some factors. Here we first keep everything,
then test a linear compression based on agreement between scans.

Use saved simulated data only. Each panel has ten matched runs per method on the same
1,000 test people. The main panel has 8 numbers per scan (seeds 6–15), the comparison
panel 10 (66–75), as in stage 123. That comparison changes several training settings
besides the loss. At 8, contrastive already passed in 6/10 runs and the autoencoder
0/10. At 10 the counts were 10 and 0. The secondary panel is the small region from
stages 302 and 352, random batches, 8 numbers per scan, seeds 6–15. There the loss
comparison is tighter but the autoencoder was still improving and the region was
chosen to cover the faint spot. This tests the combination on existing models only.

- Compare every single run with ten trios in each panel. Trio i contains runs i,
  i+1 and i+3 in increasing seed order, wrapping at ten. Each run contributes three
  times, with the same trios for both methods. The trios overlap. Give exact counts
  for these panels, no test treating them as independent.
- **Join** the three codes side by side for each scan. All three runs cost the same
  number of encoder evaluations in each method. This triples the output width.
- **Compress** on the two main panels. From the 2,000 training people alone, whiten
  each run and scan type separately (make the directions have equal variance,
  with a ridge of .01 times mean variance for stability). Join these, then use
  the first d left and right singular directions of their cross-covariance, where
  d is one run's width. These are linear projections that favour patterns shared
  between scan types. At test time each scan type uses only its own three codes.
  The small region has no saved training codes here, so test Join there only.
- Read all own parts together through the same kernel ridge regression, using
  stage 278's scorer and settings unchanged. An own part is a factor's variation
  beyond its causes. Read T1 and FLAIR separately and also read both side by side.
  Check row identity and settings, and reproduce the original single-scan complete
  counts and the region's spot counts (7 vs 0). Stop on mismatch.
- Main measure at 8 is completeness. The weakest direction of all seven own parts
  and the weakest in the ventricle–burden pair must both reach .40 explained variation
  in each scan type. **Widens on completeness** if contrastive reaches at least 9/10
  and its lead grows by at least two of ten. Judge Join and Compress separately.
- **Average reading** is a different question. Mean R² across every own part with
  both scans, also the average of the two single-scan scores. A wider lead needs a
  contrastive improvement and an increase in contrastive minus autoencoder of at
  least .01 each. Always show the change in each method. Also report the weakest
  direction and individual factors. Never infer a bias difference from a reading.
- On the region, describe the same averages and whether the spot reaches .40 from
  each scan alone. No location or label is used to build any representation.
- Expected at 8 before scoring: Join passes completeness, Compress may discard an
  uncommon factor. At 10 there is no room to improve completeness. The autoencoder
  may gain as much in the average reading. In the region I expect a more consistent
  reading of the spot. This cannot establish an improvement on real scans.

## Separate effect check added before seeing any new recovery or bias result

28 Dec 2026 09:08 GMT. A better reading may leave the treatment estimate unchanged.
Describe both scans together on both main panels, every method and arm. Use the
200 simulated studies from stage 306 (seeds 100–299), same treatment and outcome
draws, true average effect 1, same estimator, folds and fixed penalties. Bias is
mean estimate minus truth. Use both scans side by side as saved. For Join rescale
each two-scan run by its own root mean square training column spread to balance
runs. For Compress use the projected values. Verify the original 10-unit contrastive
estimates against stage 306. Report changes in bias and in the lead, defined as
autoencoder bias minus contrastive bias. Pair across studies and show a 95% interval
resampling the studies, conditional on these same people and ten runs. A larger
lead needs less contrastive bias and an increase in the lead, both intervals above
zero. Show sizes even if the intervals include zero. Expect a small contrastive
gain at 8, uncertain whether the lead grows.

## Separate look at saved ADNI averages, 28 Dec at 09:11 GMT

This is an exploratory reanalysis. The contrast in the plain mean was already
visible in stage 371's plot inputs. It combines scan types within one model,
independent of the synthetic three-run test. No subject records, training or
scoring of new people. ADNI is the Alzheimer's Disease Neuroimaging Initiative.

For 1 mm whole-brain scans, compare two ways of using the same pair of codes.
Side by side uses both codes. Average uses the mean of corresponding coordinates
after centring and scaling each view on the network training people. Contrastive
training pairs these coordinates. An autoencoder can use different coordinates.
Use the same number of training steps for the two losses within each run.
Stage 315 fixed averaging for contrastive and side by side for the autoencoder.
Keep the autoencoder's side-by-side result intact. Check its averaged version
and allow it the better of the two wherever both scores are available.

Use stage 371's plot data for all 253 FreeSurfer measurements, 272 people outside
encoder training. The plain mean takes the middle run separately per measure,
then averages measures. Inspect the three individual runs. Verify across widths
on stage 315's 192-measure subset. Report the regional result separately.

If aggregate resamples are available, recompute the mean weighting four families
equally, using the middle of the three family-balanced run scores as in stage 371.
Check the original plain means to .0001. Pair all differences over the same 1,000
resamples of people, including the same resampled run indices for each arm.
Show the change from side by side with a 95% interval. Expect about .018 better
for contrastive, less for regional encoders. The repeated use of these people and
only three training runs limit inference. No claim about bias from this analysis.

## Autoencoder stopping check, 09:14 GMT before reading aggregate resamples

The primary comparison above uses the same steps. A stronger comparison lets
the autoencoder choose its own stopping step as well. Use the same existing
aggregate score files from stage 313 for P1 (own stop) as for P1t (equal steps).
Report the gain against the highest of those four scores on each draw. This
deliberately gives the autoencoder the benefit of choosing on the same data.
Also show each of the four families. I expect the gain from averaging to hold,
and the remaining lead to be smaller against a stronger comparison.

## Exploratory check after reading main8 and main10, 09:16 GMT

Each of the ten prescribed trios at 8 contains at least one complete contrastive
run. This could explain all ten passes. Check how often Join beats even the
best member on mean two-scan R² (separately per method, an oracle allowed to see
test scores). Then check all four trios from the four failed contrastive runs,
and the same seed sets for the autoencoder. Use Join and the same scorer. I expect
some failures will remain. These are diagnostics using the outcome to form
groups. They give no estimate of the success rate for a new run.

## Scope of the real-scan gain, 09:19 GMT after the full-table result

Use the same aggregate score files to describe the 84 measures already selected
in the older studies and the remaining 169 separately. Take the plain mean of
the middle scores per measure. For the 84, the saved simulation results in
stage 328 show a decrease in mean bias from .3287 to .3253 with averaging in
the 512-unit contrastive model. Verify it from the group scores and measure
its uncertainty with the same paired draws. Verify stage 328's scores and
intervals when holding the runs fixed. Use stage 328's gentler adjustment.
Expect a smaller reading gain in the 169, and a bias interval touching zero.
These are descriptive checks, with no selection of models, measures or settings.

**Read on 28 Dec 2026.** [Averaging scans on ADNI](#results-on-real-scans-read-28-dec-2026-at-09140920-gmt)
widened the whole-brain lead by 1.79 percentage points. [Joining three
training runs](#results-on-simulated-scans-recovery-read-at-09110918-gmt)
helped recover all seven simulated factors at eight units and
[reduced effect bias](#simulated-treatment-effects-completed-0942-gmt).
The two changes have been tested separately.

## Results on real scans, read 28 Dec 2026 at 09:14–09:20 GMT

**For the 1 mm whole-brain network, average the two scaled contrastive codes.**
Keep the autoencoder codes side by side, the better of its two options. This
is the combination from stages 314 and 315. The new checks here cover its
change in the lead, all 253 measures, the stronger of four autoencoder
settings and the change in effect bias on the earlier 84 measures.

For each training run take T1 and FLAIR, the two kinds of scan, separately.
For each of the 512 numbers subtract its training mean and divide by its
training standard deviation. Then average the corresponding numbers of the
two scans. Use this same code to predict every measure. This halves the
input width of the reader and requires no training of the encoder. Contrastive
training encourages corresponding numbers to agree. Averaging may remove
scan-specific noise. These scores alone cannot tell us why it helps.

- The 1,121 people used for scaling trained the encoder. The readers use
  five folds over 982 people with measurements. Scores are on the 272 outside
  encoder training. Seeds 42, 1 and 2 stopped at 16,000, 10,000 and 12,000
  steps respectively for contrastive. The matched autoencoder uses those
  same steps. Its own stopping rule was also checked.
- R² is the share of variation in a measurement explained on these people.
  Below, a gain is the change in contrastive R². Keeping the autoencoder at
  its best setting makes this also the change in the lead. Numbers in brackets
  are paired 95% intervals from 1,000 resamples of people and training runs.
  The saved predictions are fixed.
- The first row takes the middle of three runs per measure, then averages
  over all measures. The second gives the four families equal weight in
  each run, then takes the middle run, as in stage 371.

| Summary | Contrastive side | Contrastive average | Autoencoder side | Lead before | Lead after | Gain |
|---|---:|---:|---:|---:|---:|---:|
| 253 measures | .2499 | .2678 | .2391 | .0108 | .0287 [.0112, .0403] | .0179 [.0114, .0240] |
| Equal families | .2645 | .2824 | .2476 | .0169 | .0347 [.0133, .0425] | .0179 [.0118, .0254] |
| Original 84 | .4126 | .4429 | .3854 | .0272 | .0575 [.0384, .0735] | .0304 [.0190, .0449] |
| Other 169 | .1690 | .1808 | .1664 | .0027 | .0144 [−.0055, .0267] | .0118 [.0058, .0160] |

- **Robustness.** The plain gain was .0174, .0189 and .0171 by run. Averaging
  hurt the matched autoencoder by .0074. Its own stopping rule gave .2167
  side by side and .2147 averaged. Allowing the autoencoder the highest of
  all four scores on each draw kept the final lead and interval to five
  decimals. The gain was similar after balancing the families. The inside
  volumes and cortical volumes gained most (.0266 and .0244). Thickness
  gained .0081 [−.0041, .0159]. On stage 315's selected 192 measures the gain
  was .0225, .0224, .0095 and .0029 at 512, 256, 128 and 64 numbers respectively.
  Use the wide codes.
- **Regions.** For 16 separate regions stage 371's plain contrastive score
  went from .3030 to .3006 with averaging. This beats the absolute score of
  the whole-brain model either way. Stage 386, which used a different reader,
  chose separate region weights for both models. Their lead with equal
  family weights went from .0157 to .0088. That comparison uses just one
  regional autoencoder run. No evidence here that these changes widen a
  regional lead.
- **Bias.** For 84 selected measures on these real scans, stage 328 simulated
  treatment and outcome 100 times per measure. In the 512-unit models the
  mean error of the estimated effect fell from .32870 to .32527 for
  contrastive. The matched autoencoder gave .34162. The fall of .00343
  [−.00168, .01108] is uncertain, including when holding the runs fixed
  [−.00062, .01114]. This does not establish a benefit for treatment estimation.
- **Limits.** This is an exploratory reanalysis on frequently reused people,
  with three runs and no adjustment for examining several subsets. It does
  not measure the gain on a fresh cohort or against every possible autoencoder.

**Checks and provenance.** Only saved group scores were read by SSH with
permission. No job was submitted and no individual records were transferred.
The main four scores match the earlier rounded summaries to .0001. The
equal-family side-by-side score reproduced stage 371's three run means to
1e-9 and its interval to 1e-6. The three original bias intervals reproduce
stage 328's to 1e-9. The interval in saved.txt uses stage 371's plot draws,
which resampled each method's run indices separately. The new intervals pair
indices throughout, as in stage 371's main comparison. Both refer to these
three runs. The gain is calculated directly within a draw.

See [paired scores](aggregate.txt), [bias](adni_bias.txt), [older summaries](saved.txt)
and [figure](gain.png), regenerated with plot389.py.

## Results on simulated scans, recovery read at 09:11–09:18 GMT

**Joining runs widened the lead at eight numbers per scan.** Compression
improved average recovery but fell short of the required 9 of 10 complete
codes. The ten-number panel already had 10 of 10 complete contrastive codes.
There joining increased average recovery more for the autoencoder.

Both scans, mean R² over seven factors and ten runs or trios. Complete counts
require both single scans to pass separately. A lead is contrastive minus
autoencoder. Each change is from the corresponding single model.

| Numbers per run | Method | Final width per scan | Complete contrastive / autoencoder | Contrastive | Autoencoder | Lead | Change in lead |
|---|---|---:|---|---:|---:|---:|---:|
| 8 | Single | 8 | 6 / 0 | .8451 | .6123 | .2327 | |
| 8 | Join | 24 | 10 / 0 | .9055 | .6612 | .2443 | +.0116 |
| 8 | Compress | 8 | 8 / 0 | .8800 | .6130 | .2671 | +.0343 |
| 10 | Single | 10 | 10 / 0 | .8779 | .6169 | .2611 | |
| 10 | Join | 30 | 10 / 0 | .9039 | .6667 | .2372 | −.0239 |
| 10 | Compress | 10 | 10 / 0 | .8957 | .6295 | .2662 | +.0052 |

- On one scan, averaged over T1 and FLAIR, the lead changed by +.0161 and
  +.0312 at eight for Join and Compress. At ten the changes were −.0171
  and +.0136. The .01 rule passes for both changes at eight, and for
  Compress with one scan at ten.
- **Small region.** Both scans, mean R² over eight factors increased from
  .4994 to .5458 for contrastive and .4536 to .4734 for the autoencoder.
  The lead grew by .0266 (.0331 for a single scan). The spot passed the
  two single-scan checks in 7 of 10 single runs and all ten trios for
  contrastive, zero either way for the autoencoder. The region was chosen
  to contain the spot. These codes still miss other factors.
- The original single-run counts and stored scores passed the checks in
  score389.py. The training exports share a bank, input, gauge and ordered
  extraction in pool_check.py and warm.features. We checked the test factors,
  test codes and order across the paired exports. Training rows rely on
  that ordered export. They carry no separate row identifiers.
- Jointly processing three runs costs three encoder evaluations, including
  with compression. Trios overlap. The main simulations also differ in
  training settings beyond the loss. Nothing here shows how much pooling
  three runs would help on real scans.

[Scores for each factor, view and method](recovery.txt)

### Can three incomplete runs succeed?

Yes in this simulation. All four possible trios of the four incomplete
contrastive runs (seeds 7, 8, 9 and 14) passed. Even the lowest of their
single-scan scores for the weakest direction was .601, above the .40 line.
The autoencoders with these same starts passed in zero of four trios.
This is a diagnostic designed after seeing which runs fell short. The groups
overlap and do not estimate how often a new trio would succeed.

Among the ten trios set beforehand, both models beat the member with the
highest mean two-scan R² every time. Relative to that best member the mean
gain was .0194 for contrastive, .0388 for the autoencoder. So the advantage
for **completeness** is more convincing here than the advantage in **average
reading**. In the four failures, contrastive still read some of the variation
in burden beyond its causes. With the autoencoder that score was below zero
in both scans. Joining can help recover weak information across models.

[Comparison with the best member and results for the four trios](diagnostic.txt)

## Error in a single study, 09:26 GMT

Exploratory after seeing the mean bias of single and joined contrastive codes
at eight. A reduction in bias could cost precision. Also report the square root
of the mean squared error across all ten runs and 200 simulated studies for
every method and combination. This includes variability as well as bias.
Show the paired change in this error by resampling studies, keeping the runs
fixed as in bias_rules.md. Expect a smaller change than in bias. This helps
judge usefulness and does not alter any verdict above.

## Simulated treatment effects, completed 09:42 GMT

The true effect was 1. Bias is the mean estimate minus 1. The lead here is
autoencoder bias minus contrastive bias. A positive change in the lead means
contrastive improved more. Intervals use 10,000 paired resamples of 200
studies on the same people and runs. They exclude uncertainty from training
new networks or sampling another group of people.

| Starting width | Method | Contrastive bias | Autoencoder bias | Lead | Change in lead with 95% interval |
|---|---|---:|---:|---:|---:|
| 8 | Single | .0731 | .1342 | .0611 | |
| 8 | Join | .0391 | .1088 | .0698 | +.0087 [+.0050, +.0125] |
| 8 | Compress | .0488 | .1211 | .0723 | +.0112 [+.0076, +.0147] |
| 10 | Single | .0669 | .1262 | .0594 | |
| 10 | Join | .0373 | .1007 | .0634 | +.0041 [−.0001, +.0082] |
| 10 | Compress | .0494 | .1125 | .0632 | +.0038 [+.0005, +.0070] |

- **Eight numbers.** Both approaches passed the bias rule. Join had the
  lowest contrastive bias and every trio passed the completeness test.
  Compression gave the bigger lead because the autoencoder gained little.
  Compression missed the completeness target. The error in one study, measured
  as the square root of the mean squared error, fell from .127 to .097 with
  Join for contrastive and from .176 to .159 for the autoencoder.
- **Ten numbers.** Contrastive bias fell in both. The increase in the lead
  was uncertain for Join. Compress passed the rule by a small amount.
  For Join the error in one study fell from .115 to .098 for contrastive
  and from .168 to .152 for the autoencoder. The advantage in bias and the
  advantage in mean factor recovery can move in different directions.
- **Checks.** The 2,000 earlier estimates matched stage 306 exactly. Twelve
  tests passed, including a direct check on the first and last study in
  one run per panel, method and combination. No contrastive result depends
  on making the autoencoder worse than the single model in these bias tests.

[Paired bias changes](bias.txt) and [error in a single study](precision.txt).

## How to use the two methods

The whole-brain comparison combines scan types **within one training run**.
Use `pool389.average_scans(train, new)` with paired T1 and FLAIR arrays of
shape (2, people, 512), in that order. It returns the 512-number training
and new codes. Never fit the scaling on the new people.

The new simulation combines **different training runs of the same method**.
There is no reason for coordinates across runs to match. Use
`pool389.join(codes)` on an array of shape (3, 2, people, width), then read
all factors through one common predictor. For the original output width use
`maps = pool389.fit(train)` on paired training data and
`pool389.project(maps[v], new[:, v])` separately for each scan type v.
Neither transform needs anatomy labels or additional people.

**Next comparison on ADNI.** Test the new three-run method on the already
matched 1 mm whole-brain models. First scale and average within each contrastive
run and keep the two autoencoder codes side by side within each run. Also
allow both choices for both models using only training folds for choosing.
Join runs within each model, keeping the same people, labels, folds and
number of model evaluations. Compare each gain to its single-run baseline
and report their difference on the same 253 measures. Score simulated
treatment bias separately. A fair regional comparison needs three matched
autoencoder runs there too. This experiment has not been run.
The separate comparison planned in stage 390 first rotates one scan's
coordinates to align with the other and lets the reader weight their
difference. That stronger autoencoder baseline is outside the four
settings tested here.

### Reproduction

From the repository root in monai_env, run the local reports in sequence.
The saved simulation bundles and training exports must be present.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/out/burden_feasibility_20261102:$PWD/out/regional_pilot_20261028/shim:$PWD"
cd out/burden_feasibility_20261102/causal/stage389
sha256sum -c rules.sha256
python -m unittest test389
python saved389.py > saved.txt
python score389.py --jobs 10
python report389.py > recovery.txt
python diagnostic389.py > diagnostic.txt
python bias389.py --jobs 10 --panels main8
python bias389.py --jobs 10 --panels main10
python bias389.py --report > bias.txt
python precision389.py > precision.txt
python plot389.py
```

Two local processes stopped before finishing their assigned panels.
They were restarted with the same scoring rules. The ten-number comparison
was then resumed from completed arms with work split into smaller batches
of ten studies per task. The studies, folds, people and thresholds stayed
fixed. The saved inputs and task numbers were checked on resuming. Use `--resume` only to continue an interrupted
run of the same code and data. Checks after the initial scoring also verify
the bank, T1 input, stored gauge and residual setting in the saved metadata.

For an authorised read of the existing ADNI group scores, the following
pipes only the named statistics into local memory. The earlier plot can
be regenerated from the saved text alone.

```bash
set -o pipefail
ssh -o BatchMode=yes aicheadnode 'nice -n 10 /usr/bin/python3 -' < extract389.py | python aggregate389.py > aggregate.txt
ssh -o BatchMode=yes aicheadnode 'nice -n 10 /usr/bin/python3 - --bias' < extract389.py | python aggregate389.py --bias > adni_bias.txt
```
