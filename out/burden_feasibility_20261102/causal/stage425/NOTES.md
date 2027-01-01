# Stage 425: the 1 mm networks on about 1,350 new people (AMIGO)

**Approved:** Natalia, 29 Dec 2026 07:55 GMT, chose "Test on AMIGO" on the card "Test the 1 mm networks on about 1,350 new people from AMIGO?". Beside it: "Rules first, no new training. The saved 1 mm networks read brain volumes in about 1,350 people they never saw. Up to 2 GPU hours, then one job without a GPU." That covers one export of codes (at most 2 GPU hours, a repeat after a crash included) and one scoring job. Not covered: training, other networks, more jobs.

Rules proposed by the project's assistant (07:31 GMT) and accepted by it in this form (08:10 GMT), made exact here before any AMIGO code or volume was read; only the 162 label names of one GIF file had been looked at. The time of freezing is in `frozen_at.txt`.

## Question

In ADNI, 256 small T1-FLAIR matches beside the usual one gave a whole-brain code at 1 mm that holds more (stage 421: .330, against .269 with one match, .251 for the autoencoder and .315 for 16 region networks). Is that also true for people from other studies, whom no network has seen?

## People and codes

- SABRE, EPAD, PREVENT-AD and POPPY: everyone in stage 276's 1 mm set (`adni/stage276/extra192`) on its list without near-duplicates (`extra_keep.npy`) who has a GIF file; one T1-FLAIR pair each. Stage 417 counted 1,354 (and left one out as far off): SABRE 708, EPAD 351, PREVENT-AD 230, POPPY 65 or 64. The 98 ADNI people of that set are not used.
- Codes, 512 numbers a scan, copies 42, 1, 2, both scans side by side: many small matches (n, stage 421), one match (c, stage 276), autoencoder (a, stage 344), all at step 20,000; 16 regions (r, stage 330, 16 x 32 numbers, each region at its own stopping step, as in stage 421). All the saved networks still exist (57 files, seen on the cluster).
- **Danger:** stage 276 also has networks trained ON these people (names with `_amigo_`). The export stops if a run's report names an extra set of scans, or another set than `bank_n4_192`. All 57 reports were looked at on 29 Dec: none does.

## Measures (`measures425.json`, from the label names)

146: 48 inside the brain (the two parts of the third ventricle added together) and 98 of the cortex; the two kinds count alike. Left out by name: the four non-brain labels, fluid outside the ventricles, cerebral exterior, vessel, lesion, ventricular lining, fifth ventricle, optic chiasm.

Treated as ADNI's volumes: log(1 + mm3), a straight line on log head size taken out. Differences: head size is the sum of GIF's labels without the four non-brain ones (as in stage 417), not FreeSurfer's; the line is learned from the fitting people of each fold. A measure that is empty in more than 1 in 100 people is dropped; a person with any other empty measure is left out. A value more than five spreads from the middle of its study is held at five, the head size too (ADNI had no such step; it is decided without seeing a code, and is counted).

## Reading

ADNI's reader (stage 384: ridge, then a Gaussian kernel, wide grid), fitted and judged inside AMIGO. Five folds, each study dealt out evenly, so everyone is scored. Each study's mean is taken out of codes and measures, learned from the fitting people. R2 is counted inside the studies (spread around each study's own mean). 1,000 draws: people inside their study, and the three copies.

## Rules (the project assistant's proposal, made exact)

Main number: mean R2 of the 146 measures, both kinds alike.

1. **Ahead of the autoencoder:** small matches minus autoencoder at least .03, 95% interval above 0, all three pairs above 0.
2. **Ahead of one match:** at least .015, interval above 0, all three pairs above 0.
3. **As good as the 16 regions:** lower end of small matches minus regions above -.02.
4. **Less bias than one match:** gentler adjustment, each measure in turn the confounder of 100 made-up studies; at least .02 less, interval above 0.

HOLDS as written. DOES NOT HOLD if the whole interval is on the wrong side of the line (rules 1, 2, 4: below the line; rule 3: below -.02). Otherwise CAN'T TELL. The lead "holds in new people" only if 1 and 2 both hold.

## Checks

In the export job, the first three before any AMIGO scan is opened; a failure stops the job:
- **E1** every network was trained on `bank_n4_192` alone, with the right seed, and is saved at the right step (20,000; each region's own).
- **E2** nobody is in the ADNI set, nobody is there twice.
- **E3** the same program gives all of ADNI's test people their saved codes, T1 and FLAIR apart, for all 12 codes, within .001 of a unit's spread.
- **E4** the scans are scaled as ADNI's; T1 and FLAIR are different pictures. **E5** codes are finite, and differ between the two scans.

In the scoring job:
- **C0** codes and volumes are matched by each person's row in the scans' file, with the checksum of that file and the study compared; all 162 labels in every GIF file; exactly 512 numbers of T1 and 512 of FLAIR are read.
- **C1** the one-match code with the people of each study exchanged reads at most .01. **C2** the best kind reads at least .10. If either fails, all four answers are CAN'T TELL.
- **C3** every code met the same made-up studies; all finite.
- `recount425.py` reads the volumes again and reads all 12 codes with a reader of its own; it must agree within .0005.

Described, not ruled (the last three asked for by the project's assistant, 08:10 GMT): bias against the regions and the autoencoder, the usual adjustment, how many confounders are halved; each study alone, once with everyone's folds and once fitted on the other three studies and judged on the fourth (there the study's mean comes from its own people); the main structures by name, among them hippocampus, amygdala and each ventricle; total grey matter (cortex, vermis, cerebellar cortex, amygdala, hippocampus and the deep grey structures added up) and GIF's lesion label, both read apart and in no rule: GIF has such a label (left and right) and it is not among the 146; the group numbers of each measure, for a figure.

## What was changed in the proposal, and why

- "In all three pairs" is read as: each pair is above 0; the size is asked of their mean (as in stage 421). Asking .03 of every pair would test the luck of single copies.
- For the bias, study and head size are taken out of each confounder once, over everybody, so that every fold has the same confounder. Codes, treatment and outcome then lose their study means inside the folds.
- Checks C1 and C2 were added.
- Rule 4 asks for no pairs; they are shown beside it.

## Limits

- Volumes only. The lead in cortical thickness is not tested. On ADNI's volumes alone the leads were: over the autoencoder .089 inside the brain and .071 in the cortex, over one match .058 and .054, over the regions .009 and .000; bias .043 and .046 less than one match.
- Mostly healthier people: a smaller spread, so probably lower R2 for every code, and smaller leads in R2 with it. The lines are already lower than ADNI's leads (.03 for .080, .015 for .056), but a DOES NOT HOLD next to low readings everywhere would be weak evidence.
- GIF is another program than FreeSurfer, nobody has looked at its outlines, and it most likely drew them on the T1. The same for all codes.
- Rule 3 allows a small-match code up to .02 worse. It says "not much worse", not "equal".
- Three copies. An interval over three copies is too narrow; therefore the pairs are asked too.
- Taking out a study's mean does not take out scanners inside a study (EPAD has many sites). What a site shares can still help every code.
- Not fully untouched people: stage 417 read ten structures in them from 2 mm codes of other networks. None of the 1 mm codes here was read there, and no choice about them was made from it.

## Are these scans fair to compare? (from scripts and notes only)

Nothing found that makes the test unfair between the codes; every code sees the same pictures. One risk lowers all of them.

- Same steps as ADNI (stage 246's chain): turned the same way, each scan moved rigidly to the same template, on its own (T1 and FLAIR apart, as in ADNI), brain cut out by the same two programs, N4, same 192 box at 1 mm, brightness mean 0 and spread 1 inside the brain. The box cuts off 2.7 mL of brain at most.
- Same selection: 3D FLAIR and T1 in one session, no voxel side above 1.6 mm. No thick-slice FLAIR.
- Same check: brain outlines of T1 and FLAIR must agree (Dice .90) and be at least 300 mL. Left out: SABRE 47 of 769, EPAD 8 of 456, PREVENT-AD 2 of 232, POPPY 12 of 79.
- The chain was run on another machine than ADNI's. 19 ADNI people made again by it match their own rows: T1 r .971 in the middle (.937 lowest), FLAIR .977 (.574 lowest). That check first failed (one of 20 people was lost to the outline check) and passed after a correction that Natalia chose.
- Other scanners and sequences than ADNI's. This is the point of the test, but a drop in every code could come from it as well as from healthier people; the test cannot tell these apart.
- Regions: the same fixed places in template space are cut out, so they fit as well as the scans fit the template.

## Files

`measures425.py` -> `measures425.json`; `export425.py` (GPU job); `score425.py` (people, read, bias, result) and `recount425.py` (job without a GPU); tests on made-up data `test_score425.py`, `test_export425.py` (`run_tests.sh`); `look425.py` (are the networks there, what were they trained on).

One GPU job: limit 6,000 s over all its starts. One job without a GPU: about an hour or two (estimate). Files with one row a person stay on the cluster.

Not known before the job: whether all 162 labels are in every GIF file (if not, the job stops before any reading) and how many people have an empty cortical label.

## Correction after a crash, before any reading (29 Dec, 08:48)

The first scoring job stopped at 08:40 before it had read any code: "Input y contains NaN". GIF's files give no white-matter lesion (0 mL) in all 1,354 people, so this extra measure is constant and cannot be fitted. It is in no rule. It is now treated as the other measures are (empty in more than 1 in 100 people: not used), so the lesions are not listed. Nothing else changed: same people, measures, rules, lines and second program. `test_empty425.py` checks that. 97 people of the kept scans have no GIF file (all in EPAD); 1,354 remain, all with every measure.
