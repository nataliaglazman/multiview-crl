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
