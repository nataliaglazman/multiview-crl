<!-- PART B START -->
## Part B: rules, as given by the project's assistant (27 Dec 2026, 16:47 and 16:57 GMT; approved by Natalia at 16:57)

What Part B is: only main question 1 (Se minus T40, three runs each), one scan (T1 and FLAIR scored apart, then averaged), the gentler adjustment, all 253 measures, mean of the four family means.
- 100 resamples of people, drawn with replacement, separately within the 710 and the 272. Se and T40 always use the same resample.
- Everything is fitted again in each resample: the scaling of the codes, the choice of penalty, the adjustment models and the 5 folds. All copies of a person stay in one fold.
- 20 studies per measure, the first 20 of Part A's 100. Treatment and outcome are drawn before the resampling, so copies of a person keep the same values.
- Each resample also draws the three training runs again, in the same way as Part A's intervals do.
- Wherever people are left out to choose the penalty, all copies of a person are left out together.
- Interval: Part A's gap plus or minus 1.98 times the standard deviation of the 100 gaps. If it is wider than Part A's [.003, .027], it replaces it, and the verdict is read again with Part A's own function. The gap itself stays Part A's.
- Checks that run first and stop the job if they fail: (a) with the original people and all 100 studies it gives Part A's gap to within .000001; (b) no person is ever in two folds; (c) a code with its people shuffled leaves the bias that nothing adjusted leaves, to within .02.

## Part B: how I carry them out (mine, written before any real code was read for it)

- **Copies.** A resample is held as the distinct people with the number of times each was drawn, as weights. That is the same least squares as on the copies, and residual / (1 - leverage) is then exactly the error of all of a person's copies
  when they are left out together. Part A leaves out one person at a time by the same formula, so with everybody once the two are the same.
- **Folds.** Part A's own function deals the distinct people into five folds, so each resample has its own folds, and the original people get Part A's.
- **Penalties.** As in Part A: one ridge penalty (17 values) and one kernel width and penalty (7 x 6) per study, chosen for the outcome, used for treatment and outcome, each penalty times a tenth. The kernel stage is fitted to
  what the ridge stage leaves; leaving a person out there does not fit the ridge stage again, in Part A or here.
- **Runs.** Resample b uses the first 100 rows of Part A's draws of runs (fair344.AGAIN, seed 344). As in Part A, both codes take the same three places in their own lists of runs, though their runs are not paired.
- **First 20 studies.** All 100 are drawn, then the first 20 kept; drawing only 20 would give other numbers.
- **"Wider"** means the whole width, high minus low (.0242 in Part A; an SD above .0061 is wider). Part A's interval is lopsided (.014 below the gap, .010 above) and Part B's is not, so a wider one can still have a higher lower end. It replaces Part A's all the same.
- **Check (c)** uses Se with one scan, on the original people and on resample 0, because copies split between folds would only show in a resample. **Check (b)** counts folds per person over the copies of all 100 resamples.
- **What can come out.** The gap stays .0169, under the line, so "real difference" cannot. An SD of .0086 or more gives "cannot tell"; anything smaller leaves "clear but small".
- Near-twins are not grouped: Part A reported the standard folds.
- The SD without drawing the runs again, and the mean of the resamples' gaps, are printed beside, described only.

## Part B: limits, named beforehand

- The networks are not trained again for each draw of people. An SD from 100 resamples is itself uncertain by about 7%.
- A resample holds about 63% of the people, so its codes are read a little worse than Part A's; this may widen the interval. Twenty studies instead of 100 add a little noise as well.
<!-- PART B END -->
