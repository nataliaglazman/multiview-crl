# Stage 348: do two training runs learn the same code? A closer look, contrastive against autoencoder

**Status:** rules written 26 Dec 2026, 17:05 GMT, before this stage's code and before any of its results on real codes. The user, 26 Dec 17:00 GMT:
"Can we run a more detailed seed stability analysis". No network is trained, no GPU job, no commits, no pushes. One CPU job on the cluster (`burden-s348-score`)
and a synthetic part on this PC.

## Question

Take the same model, trained again from another random start (another **run**, or seed). Does it learn the same code? Where do two runs agree and where not: in the
strong or the weak directions, on training people or on new ones, in what both scans show or in what one scan shows? And do the outputs that matter repeat?

## Known before these rules (they are not blind to it)

- **Stage 184.** Synthetic: contrastive runs agree more (a .93 / .84 at 10 units, .91 / .76 at 16, contrastive / autoencoder). ADNI at 2 mm, 20 units: the
  autoencoder's runs agree more (.72 / .89).
- **Stage 222.** Swapping the loss or the network at 20 units does not move that gap.
- **Stage 260.** At 512 units, whole code to the other run's first 20 components: c512 .605, E512 .917, P512 (rebuilding) .957, ae512 .972.
- **Stage 267, 272, 288, 290.** Scan-only contrastive codes: .951 to .969 at 2 mm; about the same at 1 mm. Early stopping changes it by .003.
- **Stage 337.** At 1 mm the second scan, not a second code, is what helps the autoencoder.
- **Stage 344.** Reading, bias and graph of the codes used here, each with three runs. The runs' own values were printed, so their rough spread is known.
- **Stages 276 and 290 already scored the 1 mm contrastive codes** on this rule's statistic (R1e and R1, components 1-20; values in their `score.json`). So one side of
  the 1 mm rule is known, and check 2 can use it.
- **Not known:** agreement of Se, Qe, S, Qt, P1e or P1t; of any of these in bands; agreement on new people alone; agreement across scans; how alike two runs'
  predicted brain measures are; how much two runs' graphs overlap.

## Codes: 512 units, whole brain, the scan alone as input, the same 1,552 people (1,121 trained on, 431 new)

| label | what | runs |
|---|---|---|
| **Se, Qe** | 2 mm, contrastive and autoencoder, end of training (step 20,000). **Ruled** | 42, 1, 2 |
| **R1e, P1e** | 1 mm, contrastive and autoencoder, end of training. **Ruled** | 42, 1, 2 |
| S, Qt | 2 mm, contrastive at its best step, the autoencoder at the same step | 42, 1, 2 |
| R1, P1t | 1 mm, the same | 42, 1, 2 |
| R6, P6 | 1 mm, end of training, six runs: R1e and P1e plus stage 338's seeds | 42, 1, 2, 3, 4, 5 |
| U2, U1 | the floor: the network before training, 2 mm and 1 mm | 42, 1, 2 and 3, 4, 5 |
| c512, E512 | stage 260's codes, only to repeat its numbers | 42, 1, 2 |

- **Stage 338's seeds qualify.** The saved run settings (`report.json`) differ from R1e's and P1e's in the seed and the folder name only; the trainer files, bank
  and card type are the same. Their step-20,000 codes were never exported, only the checkpoints, so this stage exports them with stage 276's program on the CPU
  (stage 338 did this for its untrained codes, about 6 minutes each).
- **Floor.** At 1 mm stage 338's untrained exports (seeds 3, 4, 5). At 2 mm no scan-only untrained export exists, so this stage makes one. Both are the same network
  with random weights, drawn as stage 276's loader draws them; that is not the exact start of any trained run. Both models share the network, so one floor serves both.
- Contrastive and autoencoder settings differ in the loss only (at 1 mm the autoencoder also handled one scan type at a time, to save memory; the same gradient).

## Words

- **Component**: a principal component of a run's code (units scaled to equal spread), fitted on the training people. Low numbers are the strong directions.
- **a, the agreement**: run i's whole code predicts run j's components in people the readout did not see (stage 184's K' readout and five folds). a is the share
  predicted, each direction counted once: 1 = the same content, 0 = nothing. The plain ridge readout is reported beside it.
- An ordered **pair** (i, j): three runs give six, six runs thirty. The two scan types are read apart and averaged.

## Measures

1. **Strong and weak directions.** a over components 1-20, 1-5, 6-10, 11-20, 21-50 and 51-100, with each band's share of the code's variance. The whole code's
   variance-weighted agreement (all 512 units, stage 184's P). Linear CKA (all people; and the unbiased form on new people). How many of the first 100 directions are
   shared at .5 and at .9 (stage 184's count, by the spectrum of what is predicted; it cannot exceed 100).
2. **Training people against new people.** The readout is fitted on four fifths of the training people. The same readout is scored on the held-out fifth and on the
   431 new people. Training people are scored in random sets of 431 (mean of five), so that both sets are equally large. The drop is the difference.
3. **Shared against scan-specific.** Run i's T1 code predicts run j's T1 code, against run j's FLAIR code, and the reverse; and within one run, T1 to FLAIR and back.
4. **Do the outputs repeat?**
   - (a) Stage 344's 84 brain measures, its reader, folds and 272 new people. For each measure and pair of runs: the correlation of the two runs' predicted values,
     and their typical distance in units of the measure's SD. The SD over runs of R2. The measures that repeat worst.
   - (b) Bias left (stage 344's saved parts hold each run): the SD over runs, of the mean over 84 measures and measure by measure.
   - (c) Causal graph (stage 331's test, 400 simulated studies): the SD of F1 over runs, and how far two runs find the same brain-to-table links (links both
     find / links either finds), beside the overlap expected when the second run's graphs come from other studies.
5. **Synthetic reference, on this PC.** Stage 184's 10-unit (ten runs a model) and 16-unit (five) codes: measure 1 with bands 1-3, 4-6, 7-10 (and 11-16); for each true
   factor the median and SD over runs of its own part's R2 and how many runs lose it (below .40 in a scan type, stage 184's line).

## Rule

**Main statistic:** a over components 1-20, K', median over the pairs, contrastive minus autoencoder, at 2 mm (Se minus Qe) and at 1 mm (R1e minus P1e).

- **Clear difference** needs all three: the gap is at least .03; its 95% interval (1,000 resamples of people, the same for both) lies on one side of 0; and the two
  models' ranges over run pairs do not overlap.
- **No difference that counts:** the gap is below .03 and the whole interval lies inside +/-.03.
- **Cannot tell:** anything else.

Everything else is described, not ruled. .03 is stage 184's margin: at this number of people and three runs, equal models differed by up to .022.

**Three runs is few, and pairs of runs are not independent** (each run is in four of the six). The interval covers other people, not other runs.

## Checks. If one of 1 to 4 fails, nothing is ruled

1. Old files match their checksums; every code has the named step and 512 units; the same people in the same order.
2. This stage's code repeats stage 260: E512 .917144 and c512 .605422 (within .002).
3. With the target run's people shuffled, a over components 1-20 is within .03 of 0, for Se and Qe.
4. A second program (`recount348.py`) counts the main numbers again from saved group tables.
5. For measure 4: this stage's reads and graph scores repeat stage 328's, 339's and 344's saved ones (within 1e-6). If not, measure 4 is not shown.
6. For R6, P6 and U2: the CPU export of Se, run 42, repeats the saved GPU export (correlation of every live unit at least .999). If not, those rows are not shown.
7. Before the real run: a trial on made-up codes with a known shared and a known run-specific part.

## Expected, written before any result

- 2 mm: both around .95 to .97. "No difference that counts" 50%, "cannot tell" 30%, "clear difference" 20% (then the autoencoder ahead). 1 mm: the same.
- Beyond component 20 the autoencoder falls faster in variance; which model's runs agree more there I cannot say. On synthetic codes it is the contrastive one.
- Contrastive drops more from training to new people. T1 to FLAIR: contrastive keeps nearly all of its same-scan agreement, the autoencoder clearly less.
- Brain measures: predictions of two runs correlate about .9 for both.

## Changes to the brief

- **None to the rule.** Added: training people are scored in sets as large as the new set (measure 2); the overlap by chance (measure 4c).
- **Six runs:** bias is not shown for seeds 3 to 5, because no saved part holds it and it was not asked to be computed.
- The claim is in `STAGES_CLAIMED.md` only. `HANDOFF.md`'s next free number still reads 348, because this thread may not edit it.

- **Before the code (17:10):** check 2 also repeats R1e .968975 (stage 276) and R1 .973446 (stage 290).
- **Changed 17:25, on made-up codes, before any result on real ones: check 3 is one-sided.** With people shuffled the readout reads -.04, not 0: a reader that fits 512
  units to nothing predicts a little worse than the mean. What the check must catch is agreement that is not there, so it now asks for at most +.03 and at least -.10.
  This also means that a reads slightly low where little is shared. The main rule is not touched.
- The trial returns what was put in: the same content 1.000 (1); a fifth of each direction the run's own .625 (.64); a fifth one scan's own 1.000 in the same scan and .619
  across (1 and .64); a run-specific part in new people only 1.000 on training people and .581 on new ones (1 and .60).

## Built and submitted (26 December 2026)

- `trial348.sh`: TRIAL DONE; the recount agrees on 126 of 126 made-up numbers and notices a changed one. Real numbers so far: the synthetic part only (`synthetic.log`), which repeats
  stage 184 exactly.
- `burden-s348-score`, one CPU job, submitted once by `run_s348.sh` (watcher: `wait.log`, `wait.pid`). `make_job.py` writes `job_s348.sh` from its three `.part` files.

## Result (26 December 2026, 18:24 GMT; written 18:30)

**Nothing is ruled: check 3 failed.** With people shuffled, a over components 1-20 is -.070 to -.077 for Se but -.096 to -.104 for Qe, and the lower bound set at 17:25 was -.10.
It misses by .004, on the side that means "predicts slightly worse than nothing", not on the side of false agreement (that bound was +.03). The brief's own "about 0" is missed too.
The bound is not changed after the result. The same reader does this on made-up codes (-.041); why it is larger on real ones was not tested. The official output is `out/rule.txt`.
`show348.py` was written after the result to print the tables all the same (`out/shown_after_check3.txt`); its line "people shuffled ... passes" comes from lifting the bound
and is not a pass. `figure348.py` writes `out/figure.json`.

**Other checks pass.** 1: checksums, steps, people. 2: within 4.0e-07 of stages 260, 276, 290. 4: 126 numbers agree. 5: within 1e-12. 6: lowest unit correlation 1.000000. 7: trial.
Nothing is missing. Bias for seeds 3 to 5 was left out, as said above.

**Described only** (median over pairs; contrastive / autoencoder at the end of training; three runs, pairs not independent):

- **Components 1-20:** 2 mm .971 / .975, gap -.004 [-.005, -.004]; 1 mm .969 / .974, gap -.005 [-.005, -.004]. Ranges apart. The words would have been "no difference that counts" twice.
  With six runs at 1 mm the gap is +.001 [.000, .002], ranges overlap; the autoencoder's pairs spread more (.948 to .975 against .960 to .971), mostly because of seed 4.
- **Weaker directions:** 21-50 .943 / .937 and 51-100 .852 / .850 at 2 mm; .939 / .927 and .843 / .824 at 1 mm. Whole code by variance .943 / .890 and .940 / .854.
  CKA goes the other way: .925 / .960 and .920 / .951.
- **Floor:** untrained 2 mm .643, 1 mm .463 over 1-20; near 0 beyond component 50.
- **New people:** 1-20 .970 to .960 / .976 to .963 at 2 mm; .969 to .957 / .975 to .959 at 1 mm.
- **Other scan type, another run:** .922 / .662 at 2 mm, .926 / .675 at 1 mm. On new people alone .785 / .610 and .806 / .630: the contrastive codes lose much of it there.
- **Brain measures:** predictions of two runs correlate .951 / .958 (one scan), .951 / .964 (both scans) at 2 mm; .944 / .956 and .940 / .962 at 1 mm. SD of the mean R2 .003 to .014,
  of the mean bias .001 to .008. Graph links both runs find: .67 to .78 of those either finds (chance .04 to .05); SD of F1 .003 to .035. Wrong links repeat less (.27 to .40).
- **Synthetic:** contrastive runs agree more, .934 / .843 at 10 units and .907 / .757 at 16; none in the first three directions, all in the weaker ones. The autoencoder's runs
  miss the same factors every time (burden 15 of 15 runs), with small spread. Stable is not complete.

**Expected and found.** Hit: both .95 to .97 or just above, "no difference that counts" (as a described word); the autoencoder clearly less across scans.
Partly: contrastive keeps nearly all of its agreement across scans on training people only. Missed: contrastive does not drop more to new people (-.011 against -.013 at 2 mm).
Predictions correlate about .95, not .9.
