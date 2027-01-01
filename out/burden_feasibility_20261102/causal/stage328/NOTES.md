### Stage 328: on ADNI, does the contrastive loss by itself leave less bias, and where does it read more? (saved codes, no training; claimed 23 Dec 12:03, rules written 23 Dec 12:12, before any of its code or results; desktop session 0cb0e764)

The user (23 Dec): "yes, write the rules for both bias tests and update the draft with any new results". The question they answered: one test "using the
matched 1 mm pairs on ADNI, which could also show which measures the lead comes from", and one in simulation (stage 329). Nothing runs until the user says so.

- **Why.**
  - Stages 313 and 315 trained pairs of models at 1 mm that differ only in the loss. One loss picks out the same person's other scan (**contrastive**).
    The other rebuilds the scan (**autoencoder**). The contrastive code reads more of the brain at every width: R² .32 against .26 with 512 units.
  - Reading more need not mean less bias. Stage 318's region codes read more and saved only half of what the cost rule promised.
  - Stage 323 found less bias with the contrastive code than with the autoencoder, but only with one scan, and those two models differ in more than the loss.
  - So two questions are open. Does the loss by itself leave less bias? Does its lead in reading reach the faint measures, or only the strong ones?

#### Terms

- **Code:** the numbers a model gives to one scan: 512, 256, 128 or 64 of them ("units").
- **The test (stage 304):** one real brain measure drives a drawn treatment and a drawn outcome. The true effect is 1. We adjust for a code instead of the
  measure. **Bias left** is the average estimate over 100 drawn studies, minus 1. With nothing adjusted it is .63. There are 84 measures.
- **Gentler adjustment (stage 323):** treatment and outcome are read from the code with the settings chosen for the outcome, and every penalty is a tenth of
  what was chosen. **As now:** each with its own settings, penalties as chosen.
- **One scan:** the T1 code alone and the FLAIR code alone, the two results averaged. **Both scans:** each loss read in the way that stage 315 fixed for it:
  the contrastive T1 and FLAIR codes averaged into one, the autoencoder's side by side.
- **Own stop, partner's step:** an autoencoder is read where its own held-out loss is lowest, and again at the step where its contrastive partner stopped.

#### What is compared

Twelve kinds of saved code, three runs each (36 files): at each of four widths the contrastive code, the autoencoder at its own stop, and the autoencoder at
its partner's step. Stage 323's estimator, people (982, of whom 272 were never trained on), measures, drawn studies, folds and resamples, unchanged.

#### Rules

Everything is read on the 272 new people: the middle of three runs, with a 95% interval from 1,000 resamples of the people. **Gap** = autoencoder minus
contrastive, so a positive gap favours the contrastive loss.

1. **Bias over the 84 measures (main), 512 units, gentler adjustment. Once with one scan, once with both.**
   - **Less bias with the contrastive loss:** gap at least +.02, interval above 0, and all nine pairs of runs above 0. **More bias:** the same below 0.
     Otherwise **no clear difference**. (Stage 323's line and words.)
   - The other widths are read in the same way. The result is called **steady** only if all four widths give the same word.
2. **Lesion load alone:** the same, with .06 in place of .02 (stage 323's line for a single measure).
3. **Does the lead in reading reach the faint measures?** Stage 314 sorted the 192 measures by how much of a scan's differences between people goes with each.
   Take the faintest third (64), 512 units, both scans. Lead = contrastive R² minus autoencoder R².
   - **Yes:** lead at least +.01, interval above 0. **No, the autoencoder leads there:** the same below 0. Otherwise **not clear**. (Stage 315's margin.)
   - Second measure, same words: what is **particular** to those 64 measures, that is, the part of each that the five main patterns of all
     measures do not explain.

- Every word is given twice, against the autoencoder at its own stop and at its partner's step. If the two differ, the word is **depends on the step**.
- **Not opened yet:** stages 313 and 315 saved how well each code reads each single measure. Until these rules were written, only the averages and lesion load were read.

| Outcome of rule 1 | What the paper would say |
|---|---|
| Less bias, with one scan and with both | On real scans too, the loss by itself makes a better code to adjust for. |
| Less bias in one of the two cases only | The same, but only for that case (one kind of scan, or both). |
| Depends on the step | The contrastive code gets there sooner. An autoencoder that trains as long comes close. |
| No clear difference | The contrastive loss reads more, but we cannot show that this lowers bias on real scans. The case for the loss stays with the simulation. |
| More bias | The paper says so, next to the lead in reading. |

Rule 3 decides one sentence: whether "reads more" may be said of the faint measures, which is what the paper is about.

#### Shown beside the rules, no word

- The lead in reading and the gap in bias by type of measure (ten types) and by third, at every width. For the ten types with 99.5% intervals, because there are
  ten. Each type's share of the whole lead. The lead when lesion load is left out.
- The adjustment as now; both losses read side by side; T1 and FLAIR apart; how much a single study's estimate varies.
- **1 mm against 2 mm** (the user asked, 23 Dec): the 1 mm contrastive code against the best 2 mm one and against the 2 mm region codes. Those models differ
  in more than the scan's detail (one layer more, half the random shift), so this gets no word.

#### Gates (if one fails, nothing is read until the reason is found)

- **Files:** all code files are the named ones by checksum, at the steps named, with the same people in the same order.
- **Repeats:** what each code reads of the 84 measures repeats stages 313 and 315 within .002; what the 512-unit contrastive code reads of the particular parts
  repeats stage 314 within .002; the bias with nothing adjusted repeats stage 323 within 1e-9; the best 2 mm code's bias from T1, 14 measures, repeats stage 323 within .002.
- **Control:** a code whose people are shuffled leaves the bias with nothing adjusted, within .02, in every way of reading.
- No subject ID in anything that is copied back.

#### Can the words tell? (stage 323's made-up codes, same people and estimator)

- Two equal codes: "no clear difference" in 10 of 10 data sets, with one scan and with both. The largest gap was .016.
- A code that lacks a tenth of the other's content (R² .35 against .40) leaves .036 more bias. The rule sees it in only 5 of 10. A third missing: 10 of 10.
- The gaps expected here are of that smaller size. **So "no clear difference" would not show that the two losses are equal.**

#### Other explanations, named before the results

1. **Training length.** The two losses stop at different steps. The second reading covers this.
2. **The way of reading.** Averaging leaves the contrastive code with half as many numbers. Both side by side is shown beside.
3. **A weaker autoencoder.** It has its partner's input, layers and scans, and it did learn (stage 315's gate). It need not be the best autoencoder there is. The
   claim is about the loss in this set-up.
4. **The same 272 people** as in every ADNI test so far. The gentler adjustment and the ways of reading were chosen on them, with other codes.
5. **Drawn treatments and outcomes,** one confounder at a time. This says nothing about a real treatment.

#### Expectation (before any result)

In stage 323, with one scan, a lead in R² of .039 over the 192 measures (.058 over the 84) became a gap of .026: two thirds of the first. At that rate the 1 mm
leads would give, at 512 units, a gap of about .048 with one scan (.034 at the partner's step) and .041 with both (.026). At 64 units: .040 (.029) and .023 (.013).

- Rule 1, one scan: less bias 60%, depends on the step 25%, no clear difference 15%. Both scans: 45%, 30%, 25%. Steady over the widths: 35% and 10%.
- Rule 2: less bias with one scan 85%, with both 60%.
- Rule 3: yes for the faint third 75%; for what is particular to it 60%.

#### Cost

One CPU job on Run:ai, 16 to 32 CPUs, about 35 minutes. No GPU, no training. It needs the user's OK.

#### Filled in on 23 Dec, 12:42, before any run of the test

- **Code:** `pairs328.py` (the test, in 311 parts), its lists `codes328.json` (the 36 code files, by checksum) and `sets328.json` (measures, types, thirds), both
  written by `lists328.py`; `check328.py` (a separate recount in plain NumPy). The job `job_s328.sh` is written by `make_job.py`; `submit_s328.sh` sends it and starts the watcher
  `wait_s328.sh`. Nothing of this stage is on the cluster yet.
- **Tests, on made-up people only** (`world328.py`; `bash run_tests.sh`): the borders of every word; the lists; the averaged code is stage 313's; the whole way from the code
  files to the words, with the recount within 1e-12. Five kinds of strayed file each stop the reading.
- **Rehearsal of the job itself** (`bash rehearse_s328.sh 4`; made-up people, the cluster's folder layout, about three minutes): a changed code file stops it; a changed script stops it; the
  whole job ends with the rules; started again with one part missing it gives the same rules; a subject ID in a log stops it. To save time one process makes 299 of the 311 parts there and the
  job makes the other 12 with its own commands (`fill328.py`).
- **Found by the rehearsal:** the test's scripts load ten helper files that stage 323's job did not name by checksum (`chart_check.py`, `holds.py` and others). This job names
  all ten as they are on the cluster. Two of them, `bank.py` and `warm.py`, are older there than on this PC. The test loads them and does not calculate with them (copies in `from_cluster/`, for the rehearsal).
- **To run it, after the user's go-ahead:** `bash submit_s328.sh` (one CPU job, `burden-s328`). Its checks alone, `DRY=1`: passed at 12:40 (163 files on the cluster are the named ones, logged in, no such job or folder). No result of this test exists yet.

#### Result (job 23 Dec 12:43 to 13:50, on the user's "sure"; 68 minutes, not 35; every number is in `out/rule.txt`)

**With one scan, the contrastive loss by itself leaves less bias on real scans, at every width. With both scans, an autoencoder that trains for as long comes close.**

- **Gates pass:** all four repeats within 1e-12. A code that knows nothing leaves .637, against .630 with nothing adjusted. `check328.py` gets the same numbers (`out/recount.log`; run on this PC from a temporary
  copy of the per-measure files, which hold nothing per person, deleted afterwards).

| Bias left, mean of 84 measures, gentler | Contrastive | Autoencoder, own stop | Autoencoder, partner's step |
|---|---|---|---|
| One scan, 512 / 256 / 128 / 64 units | .337 / .347 / .348 / .369 | .401 / .398 / .406 / .419 | .375 / .376 / .387 / .405 |
| Both scans, 512 / 256 / 128 / 64 units | .325 / .334 / .338 / .358 | .371 / .365 / .367 / .381 | .342 / .343 / .349 / .370 |

- **Rule 1, one scan: LESS BIAS, STEADY** over the four widths. 512 units: gap .064 [.053, .074] at its own stop (84 of 84 measures), .038 [.028, .045] at its partner's step (78 of 84).
- **Rule 1, both scans: DEPENDS ON THE STEP,** at all four widths. 512 units: .045 [.035, .055] at its own stop; .016 [.008, .023] at its partner's step, under the line of .02, one of nine pairs of runs below 0.
- **Rule 2, lesion load.** One scan: **depends on the step** at 512, 256 and 128 units, less bias at 64 (512: .260 against .450 and .393). Both scans: **no clear difference** at any width (512: .226 against .340 and
  .276). One of the three contrastive runs (seed 1) holds lesions poorly. Without it the 512- and 256-unit codes lead; at 128 and 64 there is no lead anyway.
- **Rule 3: YES, twice.** Faintest third: .283 against .221 and .246, lead .061 [.046, .076] and .036 [.023, .046]. What is particular to it: .075 against .023 and .051, lead .053 [.044, .063] and .024 [.017, .034].
- **Where the lead comes from (no word).** From everywhere: the faintest, middle and strongest thirds give 33, 31 and 36% of it, and 98% stays without lesion load. By type (512 units, both scans, own stop; 99.5% intervals)
  it is clear for lesions (+.21), hippocampus and amygdala (+.13), ventricles (+.11), deep grey (+.09), corpus callosum (+.09), whole-brain totals (+.07), cortex volume (+.06) and surface (+.05), and not clear
  for the cerebellum and cortex thickness. With one scan it is clear for all ten.
- **Bias by kind of measure (no word, looked at afterwards; gentler).** One scan: less bias for all ten kinds at all four widths, in all nine pairs of runs, every interval above 0 (gaps .036 to .190). Against an
  autoencoder trained as long the same, but the cerebellum's interval reaches 0 at 512 and 256 units, and lesions lead in 8 of 9 pairs there. Both scans, against an autoencoder trained as long, 512 / 256 / 128 / 64 units:
  the lead stays for the ventricles (+.028, +.035, +.042, +.044, all clear) and, less firmly, for the hippocampus and amygdala (+.025 [.001, .052], +.025, +.038, +.046). It is 0 for cortex surface. For lesion load at
  128 units the autoencoder leaves less (-.053 [-.094, -.008]).
- **Usual adjustment (no word):** the same picture. One scan: gaps .044, .037, .039, .033 (own stop) and .036, .022, .026, .024 (partner's step), every interval above 0. Both scans: .030, .022, .021, .012 and
  .020, .011, .010, .005.
- **1 mm against 2 mm (no word; the models differ in more than the detail).** The whole-brain contrastive code leaves .337 with one scan and .329 with both side by side at 1 mm, against .354 and .350 at 2 mm. The 2 mm region
  codes still leave the least: .306 and .288.
- **Expectation against result.** Rule 1 with one scan came out as the likeliest word (60%), and steady, which I gave 35%. With both scans the likeliest word (less bias, 45%) was wrong; I gave "depends on the step" 30%.
  Rule 2 was wrong twice (85% and 60% for less bias). Rule 3 was right twice (75% and 60%).
- **What it does not show.** Nothing about a real treatment. No plain main patterns at 1 mm were compared; at 2 mm and with both scans they do as well as the contrastive code (stage 323).
