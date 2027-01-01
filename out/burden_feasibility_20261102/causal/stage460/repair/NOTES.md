# Stage 460: contrastive against the autoencoder with both scans, in people from four other studies

**NOT APPROVED YET: prepared only.** Natalia's own yes will be in `approved.txt`. Until then: no job, no export, no reading of any new AMIGO code, also not on the PC. Rules by the project's assistant, 30 Dec 2026, 01:47 GMT; its words stand in quotes, what was made exact stands below them.

## Question

> With both scans contrastive's code is a little ahead of the autoencoder's on ADNI in every setting we have (1 mm with small matches in both, 421 minus 427, +.011 [.003, .018]; 2 mm with small matches inside one scan in both, stage 420, +.020 [.012, .027]; 2 mm both tuned, 404 minus 353, +.045 [.028, .064], and +.019 [.011, .028] in stage 438's new splits). Do these leads hold in people from four other studies?

## People and reading

> People, volumes, folds, draws, reading: stage 425's, unchanged (SABRE 708, EPAD 351, PREVENT-AD 230, POPPY 65; 146 GIF volumes, both kinds alike), with the corrected reader of stage 431's third scoring (study means out as the very last step). Both scans side by side is the main reading.

Exact: `adni/stage425/people.npz` as saved (1,354 people), `score425.py`'s folds, 1,000 draws (people inside their study, and the three copies), R2 inside the studies, penalty grid. The straight line and both ways to choose its penalty are `score431.py`'s (third version), imported:
- each study's mean is taken out of the numbers after the scaling, learned from the fitting people;
- the answers use the exact left-out formula. If for any set its smallest denominator is not above 0, a study mean of 1e-9 or more is left, the two ways are more than .015 apart, or exchanged people read outside -.05 to .01, then ALL answers and the bias are read with penalties chosen on people kept apart, and the first line says so (stage 431's rule).
- As in stage 425 the reader cuts no far values in a code. The farthest value of each network is told.

## Codes

> Codes, copies 42, 1, 2, 512 numbers a scan. 1 mm, already saved in adni/stage425/codes: n (421), c (276), a (344). New at 1 mm: the autoencoder with small matches in its own scan (427, own256share, step 20,000), scans from stage276/extra192. New at 2 mm, scans from stage246/extra/bank with the rows of stage276/extra_keep.npy: contrastive with own-scan small matches (420, own256w4) and autoencoder with own-scan small matches (420, own256share); contrastive with small T1-FLAIR matches (415, small256w4, step 20,000); one match (333); autoencoder (344 at 2 mm); tuned contrastive (404, s404_codebatch_b64, step 20,000); tuned autoencoder (353, uniform_lr3e4 40k, step 40,000).

Exact: `nets460.py`. Letters: n, c, a as before; b 427; o and e the two of 420; s 415; p 333; q 344 at 2 mm; t 404; u 353. All steps 20,000 but u's. Stage 404's networks lie in `adni/stage404/runs`, not in `adni/runs`.

## Three questions

> Three questions, contrastive minus autoencoder, both scans: (1) 1 mm, small matches in both (421 minus 427); (2) 2 mm, own-scan small matches in both (420 minus 420); (3) 2 mm, both tuned (404 minus 353). Words: LEAD = at least .015, 95% interval above 0, all three copies ahead. SMALL LEAD = interval above 0 and all three copies ahead, but less than .015. LEVEL = the interval includes 0 and lies within .015 of zero. THE AUTOENCODER IS AHEAD (LEAD or SMALL LEAD) = the same the other way round. CAN'T TELL = anything else. "In every setting, also in other studies" only if all three are LEAD or SMALL LEAD.

Exact: the size is the mean of the three copies' differences, unrounded; an end of the interval that is exactly .015 counts as within.

## Checks

> Checks: stage 425's E1 to E5 for every new network (trained on bank_n4_96 or bank_n4_192 without an extra set of scans, right seed and step, ADNI test codes given again within .001 of a unit's spread, scans scaled as ADNI's, everything finite); the saved n, c, a read .402, .346, .324 again within .001; exchanged people at most .01; every code met the same draws; a second program agrees within .0005.

In the export job, each stops it; E1 to E3 for every network before any AMIGO scan is opened:
- **E1** the run is there, its report names its own ADNI set and no extra scans, the right seed and length, contrastive or autoencoder, and the right kind of small matches (the report says it); the checkpoint is of the right step and fits scans of that size.
- **E2** nobody is in the ADNI set or there twice; the 1 mm and 2 mm scans have the same list of people, the one stage 425 read.
- **E3** ADNI's test people get their saved codes again, each scan, within .001 of a unit's spread.
- **E4** scans have the network's size; mean 0 and spread 1 inside the brain within .02; T1 and FLAIR differ; over 40 people the 1 mm scan (averaged over 2 mm cubes) is most like the 2 mm scan of its own row in at least 9 of 10.
- **E5** all finite; the codes of the two scans differ.

In the scoring job:
- **C0** codes and volumes are matched by each person's row, study and the list's checksum; 512 numbers of each scan.
- **C1** each of the nine saved readings (three copies of n, c, a) comes back within .001. This is checked first; if it fails, the job stops before any new code is read.
- **C2** every code met the same people, folds, draws and volumes (a checksum of them is kept with each reading), and the same made-up studies in the bias. **C3** all finite. Either stops the job.
- **Exchanged people**: copy 42 of all eleven networks, the people exchanged inside each study as in stage 425. If any reads above .01, or below -.05, also with penalties chosen on people kept apart, all three answers are CAN'T TELL.
- **Second program** (`recount460.py`): its own study means, scaling, ridge, kernel, R2, intervals and words; all eleven networks, both ways to choose the penalty, the exchanged codes, the six networks of the questions from one scan, and fitted on three studies. Within .0005 of a reading, 1e-9 of an interval, same words. If it differs, the job runs on and ends with FAILED. For the bias it forms the differences and intervals again, not the bias itself.

## Described only

> Described only: T1 alone, FLAIR alone; each study alone; a reader fitted on three studies and used on the fourth; bias left, gentler and usual, for the six networks of the three questions; what small matches add to each model (427 minus 344 at 1 mm; 420 and 415 minus 333, 420 minus 344 at 2 mm); the main structures by name; one table with the 146 group readings of every network for a figure.

Bias: stage 425's program (each volume in turn the confounder of 100 made-up studies) with this reader. n's bias is counted again too, so that all six met one reader; its distance to stage 425's saved bias is told. The table is `measures.csv`.

## Known before

- Stage 425: n .402, c .346, a .324 in these people, also from one scan and by study.
- Stage 417 read ten structures in these people from the 2 mm codes p, q and u: contrastive (p) was ahead of the tuned autoencoder (u) on the third and fourth ventricle's own size (.20 and .17 with both scans). So question 3's autoencoder is not wholly unseen here; its contrastive partner (t) is.
- No AMIGO code of b, o, e, s or t exists. No choice about them was made from AMIGO.
- Stage 427's answer on ADNI (question 1's pair) was NO EDGE SHOWN by its own rule: +.011 is below .015.

## Limits

- Volumes only (GIF), no thickness or area.
- Mostly healthier people: lower R2 for every code, and probably smaller leads. A SMALL LEAD or CAN'T TELL here is weak evidence against.
- GIF most likely worked on the T1 scan.
- Within question 1 the two models have different small matches (T1 to FLAIR for contrastive, one scan for the autoencoder), as in stage 427; in question 2 both have them inside one scan, but not the same task (corrected 30 Dec, see below): contrastive's answers come from a second look at the scan with its own random move, the autoencoder's from the same look as its code; in question 3 none, and different lengths (20,000 and 40,000 steps).
- Three copies: intervals over three copies are too narrow, therefore all copies must agree.
- Three questions, no correction for asking three. "In every setting" needs all three, so it is the strict one.

## Jobs

> One export job, at most 3,600 s of one graphics card over all its starts; one scoring job without a card. Each may be sent again after a crash, so make both safe to restart and let the export save each network as it goes.

`job_export460.sh` keeps finished networks and adds up the seconds of all starts; `job_score460.sh` keeps finished readings and biases. The scoring runs its parts side by side: 110 sets on 12 workers, then the bias of 18 codes on 9 workers beside the second program.

Times expected (estimates from stage 425's and 431's jobs and from the rehearsal): export 5 to 15 minutes of one card; scoring 30 to 45 minutes, of which the readings about 5, then the bias 21 to 27 (two rounds of 9 codes, 640 to 805 s each) with the second program beside it.

## Rehearsal (30 Dec, 02:34 to 05:43 GMT, made-up people only)

Both job scripts themselves, 1,354 made-up people, 3 made-up studies a volume in the bias (100 in the job), second program agreeing each time (readings within 6e-15, intervals exactly):
- world "leads" (contrastive holds more): LEAD, LEAD, LEAD; "in every setting" YES;
- world "same" (as much): LEVEL, LEVEL, LEVEL; NO;
- world "other": THE AUTOENCODER IS AHEAD: LEAD, LEAD, LEVEL; NO.

Spoilt on purpose, all stopped or switched as they should: a network missing, a changed list of networks, a changed saved code, a test setting left on, no finished export, a reading .001 off, other draws, exchanged people who read something, a saved reading of stage 425 .002 off, a failing left-out formula (all answers moved to people kept apart), a code of other people, changed rules. A restart made only the missing pieces. The words SMALL LEAD and CAN'T TELL from an interval were met only in `test_score460.py`, not in a world.

A first full rehearsal (02:21) found a fault in the bias step (the loader called itself); repaired before the project's assistant read the code. The second program was made faster (same numbers) before that too.

The project's assistant read all the code on 30 Dec, 02:40 GMT, agreed to the changes against its rules, and found no fault.

## Correction (30 Dec, prepared from 06:12 GMT, before any AMIGO code of the eight new networks existed)

The first start of the export (sent 06:09:28 GMT, ended 06:09:40) was stopped by check E1: `nets460.py` expected the words "own scan, unmoved, share" in the reports of the 2 mm autoencoder with small matches (letter e, stage 420). The reports say "own scan, same look, share". The network is the right one; the expected words were wrong. E1 runs before any AMIGO scan is opened: no scan was opened, no code made, 0 s of the 3,600 used.

Changed: these words in `nets460.py`; the limit of question 2 above; `test_export460.py` now gives its made-up reports the words of the 24 real ones (`reports460.json`, only the settings that E1 compares), because its own made-up words had hidden the slip; the checksums that follow from this. No question, rule, check, network or reader changed. `check460.py` looked on the login node, reading only, whether E1's and E2's conditions hold for the real files, and at the sizes for E3 and E4: nothing would stop the job there. E3's, E4's and E5's numbers can only be seen in the job. The approval for the restart is in `approved.txt`; the first freeze stays in `first/`.

## Files

`nets460.py`, `export460.py`, `score460.py`, `recount460.py`, `make_jobs460.py` (writes the two jobs), `cluster_checks.txt` (checksums made on the cluster), tests `test_export460.py`, `test_score460.py`, `world460.py` with `rehearse460.sh`; `look460.py` (are the networks there, what were they trained on). Files with one row a person stay on the cluster in `adni/stage460`.
