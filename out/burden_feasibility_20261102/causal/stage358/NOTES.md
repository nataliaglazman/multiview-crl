# Stage 358: does subtracting the other regions bring regional detail forward on ADNI? (no training)

**Status:** rules written 26 December 2026, 21:50 GMT, before this stage's code and before any ADNI number of it. Plan A of `/mnt/project-files/region-own-check/next-test-draft.md`.

**Approval.** On 26 December 2026, 21:36 GMT, the user (Natalia) chose "Yes, one Run:ai CPU job" on the card "Test the improved region idea on ADNI next, without training?" The card said: "No training. Shows whether real regions hold detail that the rest of the
brain now hides. I write the rules first, and only group results come back." Covered: one CPU job; if Run:ai starts its pod again, that is the same job. **Not covered:** training, a second job, commits, pushes.

## The question

Stage 305 trained one network per region on the region as it is. Such a network can stop early, because clear things that the whole brain shows already tell people apart. The improved idea: predict each person's region from their OTHER regions,
subtract that, and train on what is left, with the whole-brain code kept beside. On made-up people and scans this helped (stage 342, "Looked at again"). Real brains hold many personal details that made-up scans lack, so only ADNI can say
whether anatomy moves forward there.

## What is compared

Nothing is trained. A **list** stands in for a region's network: the things that T1 and FLAIR share in that region, strongest agreement first, found without labels.

- **Scans:** `adni/bank_n4_96` (2 mm, what stage 305's networks saw), its 16 regions (`stage305/geo16.npz`), T1 and FLAIR apart until the last step. Every fit below uses the 1,121 training people only.
- **Ordinary list:** the region's voxels in 100 principal components a scan, then the pairs of directions that agree most between T1 and FLAIR (canonical correlation). The first 32 pairs are used, 16 x 32 = 512 numbers a scan, as many as a
  region code has.
- **New list:** the same after subtracting what the rest of the scan predicts. Predictor: the 100 strongest components of the scan in blocks of 4 voxels, without the blocks that touch the region. Prediction: kernel ridge, strength chosen by
  leaving one person out. A training person's own scan is never used for their own prediction.
- **Control list:** the new list with other people's scans as the predictor.
- The functions are `causal/stage342/depth342.py`'s, unchanged. 100 components, 32 pairs and blocks of 4 were fixed on the made-up scans; nothing is chosen on ADNI.
- **Codes read:** the whole-brain code (C512, 3 seeds) beside each list.
- **Score:** stage 305's, unchanged: its reader with one kernel per block, 982 people with FreeSurfer measures in five folds, scored on the 272 that no network, component or list was fitted on. M = mean held-out R2 over the measures the image
  can read. **Own table** = the own part of each measure (minus the table's top five components), 37 readable. **Whole table** = the measures as they are, 192 readable.

## The rule

D = M(whole-brain code + new list) - M(whole-brain code + ordinary list), own table, stage 305's 95% interval (1,000 resamples of the 272 people).

| result | verdict |
|---|---|
| D at least +.02, interval above 0, and the same difference on the whole table above -.02 | **GO:** I recommend training region networks on what is left, and ask |
| D below +.01 | **DROP** for ADNI, in this form |
| anything else | **NOT DECIDED** |

**Read beside it, no line of its own:** the same difference with today's trained region codes (stage 305, R512) also beside. If its interval is not above 0, today's region codes may already hold what the new list brings. Then a GO means a pilot
of four regions, not sixteen.

## Gates (if one fails, nothing is decided)

- **V:** the region map, the scans' people and every shared script are the ones named (checksums).
- **R:** C512 and R512 repeat stage 305's four numbers within .002, with 192 and 37 readable measures.
- **X:** the control list beside the whole-brain code gains less than +.01 over the ordinary list, own table.
- **S (is the list a stand-in at all?):** on the own table the ordinary list alone reads at most .02 less than stage 317's plain components of the same size (P32, known: .172).

**S is changed from the draft that the user saw.** The draft asked the ordinary list to read at least 70% of what the trained region codes read (.283). I had overlooked stage 317: plain components of any size reach 53 to 63% of it. So that line would
very likely fail whatever the truth, and the job would be wasted. Now S only asks that sorting by agreement is no worse than plain components, and the share of the trained codes' reading is reported in the first lines as the measure of
how weak a stand-in the list is.

## Described only (cannot change the verdict)

- **Other settings:** 16, 32 and 64 pairs of either list; 50 and 200 components in the predictor; ordinary and new list together (does a longer list do as well as the subtraction?).
- **Each list alone,** beside P32 and R512; medial temporal, deep grey and ventricle measures apart; whether the lists help the same measures as the trained region codes do.
- **With labels:** how well a ridge taught with labels reads the own parts from all regions' voxels, before and after the subtraction. Does the subtraction destroy them?
- **In the 431 people nothing was fitted on:** how much of each region the others predict; how well the pairs still agree between T1 and FLAIR; how much of a region's list the other 15 lists predict (overlap), for both lists and R512.

## Before the job may run

1. The build, on stage 326's made-up scans, must give the lists of `depth342.py` (regions g01 and g09).
2. Made-up people, from scans to verdict: a world where the subtraction must win gives GO, one where it brings nothing gives DROP, and wrong inputs are refused.
3. The job script itself runs through in a copy of the checkout on made-up people, killed while building and while reading, with the same report as without.

## Expected (low confidence)

NOT DECIDED 40%, DROP 30%, GO 30%. S passes 90%, X 95%.

## Limits

- A list is linear and not a network. On the made-up scans it agreed with training in the two regions looked at. The trained codes read much more than any plain list.
- One map of regions, 2 mm, FreeSurfer's measures only. The interval covers which people are scored, not which people the lists were fitted on.
- It can't show whether a network trained on what is left would memorise people instead (stage 267's failure).

---
Everything above this line is the rules as frozen in `rules_frozen.md` (sha256 64330642afb2..., 26 Dec 2026, 21:48 GMT). Below: what happened.

**Added to "Described only" after the freeze, before any ADNI data was opened for this stage (they cannot change the verdict):**
- both lists with the region itself in 50 and in 200 components (sides CO_50, CN_50, CO_200, CN_200);
- how much of a region's numbers FreeSurfer's measures explain, for both lists and the trained region codes ("anatomy" in rules.txt).

**Checks before the job (26 Dec, 21:50 to 22:15 GMT; all in the cloud container of this thread, on made-up data, with stand-ins for torch and monai, which are only imported).** Final files: lists358.py 697616760576, job_lists.sh 0a5006a73c27.
1. Stage 326's made-up scans: `lists358.py` gives the lists of `depth342.py` (regions g01 and g09), identical. The spot from the first 16/32/64 pairs: g01 ordinary -.02 / -.02 / +.21, new +.06 / +.42 / +.60; g09 ordinary +.11 / +.72 / +.71, new +.67 / +.70 / +.69.
2. Made-up people, from scans to verdict: a world where the subtraction must win gives GO (own table +.098 [.080, .115], control .000), one where it brings nothing gives DROP. A third world (nothing regional at all) gave DROP on the version before the additions above.
3. The job script, killed after 3 regions, after 7 reads and after 30 reads and started again: every read made once, the same report as in one go. It refuses a subject ID in a file it hands back and a changed script. The watcher was rehearsed the same way.
- Two things came out of the checks and were changed before the final version, on made-up data only: a wider grid of ridge strengths for the described ridges (with few inputs the old grid read unrelated numbers at -.1), and the test driver's import path.
Units test on the lab PC (real torch and monai, 22:17 GMT): PASS.

**26 Dec 2026, 22:18:19 GMT: submitted `burden-s358`** (Run:ai, 16 CPU, 64 GB, no GPU; approved by the user on 26 Dec at 21:36 GMT, "Yes, one Run:ai CPU job"). Watcher: `wait.log`, `wait.pid`.

## Result (job finished 26 Dec 2026, 22:42 GMT; one start, 24 minutes)

Gates V, R, X and S pass. **VERDICT: DROP.** Subtracting what the rest of the scan predicts makes regional detail harder to read on ADNI, not easier.

| held-out M (R2), own table, 37 measures | region as it is | after subtracting | difference |
|---|---|---|---|
| list beside the whole-brain code (**the rule**; GO needed +.02) | .241 | .225 | -.016 [-.023, -.008] |
| the same, trained region codes also beside | .294 | .286 | -.007 [-.013, -.001] |
| the list alone | .174 | .082 | -.091 [-.108, -.076] |
| the region's voxels, read with labels | .207 | .068 | -.140 [-.155, -.122] |

Whole table (192 measures), the same rows: -.008 [-.014, -.003], -.001 [-.005, +.002], -.118 [-.136, -.100], -.150 [-.167, -.130].

**Described only:**
- The control (other people's scans as the predictor) changes nothing: -.000.
- Every other setting points the same way, all intervals below 0 (own table): 16 / 64 pairs -.010 / -.016; predictor of 50 / 200 components -.009 / -.021; region in 50 / 200 components -.014 / -.011.
- 3 of the 37 measures read better (the best by .014), 14 read worse by .02 or more. No group gains: own table deep grey -.012 [-.030, +.006], ventricles -.014 [-.032, +.004]; whole table medial temporal -.008 [-.017, +.003], deep grey -.007 [-.023, +.008], ventricles -.019 [-.033, -.007].
- The rest of the scan predicts .24 [.15, .42] of a region's T1 and .22 [.15, .36] of its FLAIR in new people (mean and range over the regions).
- The subtraction does make the regions' lists overlap less (.26 -> .04 of a list's numbers are predicted by the other 15), but what is left is hardly anatomy that FreeSurfer measures (its measures explain .04 -> .00 of a list's numbers; .11 of the trained region codes').
- Best reading of the own table: trained region codes with the whole-brain code, .294 (region codes alone .283, whole-brain code alone .233).

**Why the made-up scans pointed the other way (an explanation, not tested):** the planted spot of stage 326 was drawn independently of everything else, so the subtraction left it whole. The regional detail FreeSurfer measures mostly goes together with the rest of the brain, so it is subtracted too: with labels, a third of it is left (.068 of .207).

**How far to trust it:**
- The list is a weak stand-in for a network. It adds only +.007 [-.006, +.020] to the whole-brain code, where the trained region codes add +.061 [+.050, +.073].
- Gate S replaced the draft's line (70% of what the trained region codes read) before any ADNI data was opened. The ordinary list reads 61%, so by the draft's line nothing would be decided. The row with labels doesn't depend on the lists and says the same, but it is a linear reader and had no rule.
- FreeSurfer's measures can't show details they don't measure, such as small lesions.

Run:ai lists the job as "Failed" ("issues with your connection to the cluster"); its own log shows one start and JOB DONE. Per-person files stay on the cluster in `adni/stage358/`. Nothing committed or pushed.
