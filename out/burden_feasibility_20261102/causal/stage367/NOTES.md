# Stage 367: free checks before a patch-matching pilot

Claimed 27 Dec 2026. No training, no GPU; at most one CPU job. The user, 27 Dec 2026, 08:42 GMT, chose "Free checks only" on the card "Run the patch-matching pilot, up to about 15 GPU hours?". The brief is the project assistant's (08:43 GMT).

<!-- RULES START -->
## Rules (27 Dec 2026, before any score of this stage)

### Question

Stage 330's 1 mm region networks (16 regions) read little of what is particular to the hippocampus and entorhinal cortex. A patch-matching loss could help only if that detail is lost on the way, and a pilot is only worth running if the
272 scored people can show its gain. Three free checks. No training, no GPU.

### Main score

The mean held-out R2 of **six own parts, read from T1's code only**: hippocampus volume (ST29SV, ST88SV), entorhinal volume (ST24CV, ST83CV), entorhinal thickness (ST24TA, ST83TA). Own part as in stage 330: the 253 FreeSurfer measures
adjusted for head size and standardized on the 710 training people, minus the table's top 5 principal components (stage 187's `own_parts.py`, k = 5). Beside it: whole hippocampus volume (left and right, head-size adjusted, nothing else removed).

Two facts found in the code before the rules were frozen, which the brief did not have:
- **Stage 330's stored numbers are the mean of the T1 and the FLAIR reading**, the middle of the copies, by a reader that takes turns over all 982 people (five folds) and is scored on the 272. They are not a 710-to-272 reading. So the
  reproduction below is done stage 330's way (both scans), and T1 alone is then taken from the same reads.
- **The 710 were all among the networks' 1,121 training people; the 272 were not** (they are validation and test people). To be counted in the job.

### Gate (if it fails, nothing is read)

- **R:** stage 330's reader, run again on its saved codes, gives its twelve stored own parts (16 regions, three copies; 64 regions, one copy), each within .002.
- **F:** the forward pass on the cut scans gives the saved T1 codes of g09 and g10 (largest difference under .001 of a unit's spread), for all three seeds and for the untrained networks.

### Check 1: is the detail lost in the last step?

Networks g09 and g10 of arm F16, seeds 42, 1, 2, each at its stopping point, the T1 network, no random moves.

| name | what is read (g09 and g10 side by side) | numbers |
|---|---|---|
| a | the codes | 64 |
| b | the last map before the linear layer (6 x 6 x 6 x 64) | 27,648 |
| c | the map before it (12 x 12 x 12 x 64) | 221,184 |
| d | b and c from untrained networks, seeds 42, 1, 2 | as b, c |
| e | the raw voxels of the two regions | about 280,000 |

- **One reader for all:** linear kernel ridge on every feature, each centred and scaled on the 710 (constant ones dropped). Its strength is chosen for each measure by leaving one of the 710 out, from 23 values. Fitted on the 710, scored on the 272.
- **Beside it,** no verdict: the same ridge on the top 64 and 256 principal components of those standardized features (fitted on the 710, natural proportions); stage 330's own reader on a.
- **Point:** the mean of the three seeds' scores. **Interval:** 95%, 10,000 resamples of the 272, the same for every code.
- **"Already there"** if b or c (all features) beats a by at least .04, its interval is above 0, and the difference is above 0 in each of the three seeds. b and c are two looks: both are given.
- **"Training did not put it there"** is added if the layer that passes does not beat the same layer untrained AND the raw voxels, each with an interval above 0.
- **Otherwise:** "not there, as far as these readers can tell".
- **Described, because the 710 were seen in training and the 272 were not** (a reader fitted on people whose maps are partly memorised may carry over badly): the same ridge with stage 330's five folds over the 982, scored on the 272.

### Check 2: can the test see a gain of .04?

The standard error is the spread of the difference in the main score over 10,000 resamples of the 272. Codes read with stage 330's own reader and folds (as a pilot would be) and, beside it, with check 1's ridge.

| comparison | why |
|---|---|
| **A.** seed against seed, g09 + g10, 1 mm: the root mean square of the three pairs, divided by the square root of 3 | as if two arms of three seeds differed only by chance |
| **B.** 16 regions (mean of three copies) against 64 regions (one copy) | two different designs; one side has a single copy |
| **C.** g09 + g10 at 1 mm against the same at 2 mm (stage 305), the mean of three copies each | added by me: the closest to a real pilot of two arms with three seeds each |

- **Good enough** if the standard error is at most .0143 (then a true gain of .04 is found about 80% of the time). The word for the test: "good enough" if A, B and C all pass, "not good enough" if none does, otherwise "it depends" with each named.
- **Smallest gain found 80% of the time** = 2.8 standard errors. Also shown: the spread between training seeds, which resampling people leaves out.
- **All 982 taking turns:** five folds, ten splits; in each fold the head-size adjustment, the scaling, the five components, the reader and its tuning are fitted on the other people only. Reported: the standard error with all 982 scored, and with the
  272 only. The 710 were in the networks' training, so **the first of these is not a fair test of new people** and gets no word of its own.

### Check 3: thick slices

Among the 1,121 training people and the 982 scored people: how many FLAIR scans have slices thicker than 3 mm, from the scanner's sidecar files on this PC, checked against the converted scans' own voxel sizes. A person without a file is counted as not known.

### Second route

A second program with no shared code reads b, seed 42, both ways it can differ (its own scaling, scikit-learn's ridge, leaving one out by brute force for one measure) and must agree within .001; and counts the standard error of C from the saved predictions.

### Limits, named beforehand

One reader family, linear. FreeSurfer's measures only. The same 272 people have judged many stages. A detail that is in a map but not read linearly is missed.

### Expectation (low confidence)

Check 1: b beats a by .02 to .05; the raw voxels read about as much as the maps. Check 2: standard errors of .015 to .025, so not good enough. Check 3: none or almost none.
<!-- RULES END -->

Rules frozen 2026-12-27 08:45:02 GMT, rules367.md sha256 d4ddefbc3b05895a8e026b8ce59c2b3be58b6794bfd150684a0eb0aa3dea2b72.

## Results (27 Dec 2026; one CPU job, 08:52 to 09:10; `results/report.json`, `results/*.log`)

**Gates.** R: all twelve stored own parts come back to four decimals. F: codes made again differ by at most 6e-06 of a unit's spread. Second route agrees (scores within 1e-3, same strength; standard error of C .0081 against .0080).
The 710 are all among the networks' 1,121 training people, none of the 272 are.

**Check 1: "not there, as far as these readers can tell", but a near miss, not evidence of absence.** Main score, T1, mean of three seeds (seeds 42, 1, 2):

| read | main score | each seed | whole hippocampus |
|---|---|---|---|
| a, codes | .054 (.020 to .078) | .058, .059, .046 | .494 |
| b, last map | .084 (.044 to .114) | .077, .091, .083 | .534 |
| c, map before it | .017 (-.076 to .079) | .014, .022, .014 | .413 |
| a, b, c untrained | -.011, .014, .014 | | .092, .376, .398 |
| e, raw voxels | .036 (-.003 to .065) | one | .396 |

b - a = +.030 (-.002 to +.061; seeds +.019, +.033, +.037): short of .04 and the interval touches 0. c - a = -.038 (-.122 to +.026). With five folds over the 982 (described only) b - a = +.040 (+.006 to +.071; exactly .0397).
b beats its untrained copy by .070 (.047 to .092) and the raw voxels by .048 (.021 to .074), so what b holds was put there by training. Components of b read less: 64 give .028, 256 give .068.
This comparison's own standard error is .016, so it was itself under the bar of check 2.

**Check 2: "good enough".** Standard error, smallest gain found 80% of the time: A .0046, .013; B .0141, .040 (only just); C .0080, .022. Check 1's ridge, A: .0049. Ten splits, scored on the 272: .0044, .0121, .0081; on all 982 (not a fair
test of new people): .0026, .0066, .0047. Differences: B +.048 (.019 to .075), C +.005 (-.010 to +.021). Seeds differ by .008 (1 mm) and .005 (2 mm); adding that to C by hand gives about .010, so about .027 is found 80% of the time.
Codes that differ more than C's are noisier (b - a: .016, so .045).

**Check 3: none.** 0 of 1,121 training people and 0 of the 982 had a used FLAIR scan over 3 mm by sidecar, or over 1.8 mm by voxel size. One person's exact file is not on this PC; its sibling is 3D, 1 mm. Six people on the PC have a 4 mm coronal
scan beside or instead; two are in the bank, both with a 1.2 mm 3D scan used.

**After freezing:** the rules did not change. One mend to `one367.py` before any real score (an old gate file is not reused). The expectation was wrong on check 2.
