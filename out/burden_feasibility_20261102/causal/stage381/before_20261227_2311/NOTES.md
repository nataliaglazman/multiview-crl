# Stage 381 (quick look): is there information left in our codes after FreeSurfer and the scanner?

Asked for by Natalia on 27 Dec 2026, 21:23 GMT: "can we just measure if there is information left after correcting for all the freesurfer and scanner factors? would that be quicker? iw ant to have
an answer in the next 20 mins". One CPU job on saved codes, nothing trained. Written before any result, but in a hurry: a quick look, not a full test with rules.

- People: stage 371's 982, scored on the 272 new ones. Codes: 16 regions (1 mm), whole-brain contrastive (2 mm), tuned autoencoder (2 mm), three runs each.
- Taken out of every code unit, by people of the other folds: 253 FreeSurfer measures and head size; site, scan protocol, phase and field strength, and five numbers about the brain mask; then also age
  and sex.
- **What counts as information:** what is left in one scan's code must predict what is left in the other scan's code of the same new person. One scan's noise cannot do that. YES if this part is at least
  .02 of the code, with its interval above 0, and other people's codes give nothing.
- **Is it useful?** Does the left-over part predict 155 other labels (cognition, blood and PET markers, white matter, lesions, hippocampal subfields) beyond FreeSurfer, scanner, age and sex? Described.
- Limits: both scans are from one visit and are lined up with each other, so what they share can still be head position, or lining up, and not only anatomy.

## Results (27 Dec 2026, 21:34 to 21:38 GMT; read after the question above was written)

People: 792 of the 982 have FreeSurfer, scanner, age and sex data; scored on the 219 new ones among them. Files: `back/left.json` (main), `back/exact.json` (check of "explained"). Script tested on
made-up data first: a planted left-over was found, nothing planted gave .000.

**Answer: YES, by the line written above, for all three codes.** Shares of the whole code, average of three runs, all covariates taken out (253 FreeSurfer measures, head size, 55 scanner, site and
protocol columns, five brain-mask numbers, age, sex):

| Code | explained | left, in both scans (cautious) | left, one scan only | left, in both scans (as planned) | other people's scan |
|---|---|---|---|---|---|
| 16 regions, contrastive, 1 mm | 28% | **34%** (runs 33, 34, 34) | 38% | 49% (runs 49, 49, 49) | -1% |
| whole brain, contrastive, 2 mm | 39% | **33%** (32, 33, 33) | 28% | 52% (50, 52, 53) | -1% |
| whole brain, tuned autoencoder, 2 mm | 27% | **11%** (12, 11, 11) | 62% | 17% (17, 17, 17) | -1% |

- "As planned": a reader fitted on about 630 people takes the covariates out of the others. With 313 columns it takes out too little (13%, 20%, 21% explained). Corrected for the number of columns
  (adjusted R2, all 792 people, `exact381.py`), 28%, 39% and 27% are explained. "Cautious" takes that whole difference off the shared part. exact381's own shared part (42%, 50%, 10%) also uses the
  people who trained the networks, whose two scans were trained to agree, so it is not used.
- FreeSurfer alone explains 26%, 36% and 24%; scanner, site and protocol alone 8%, 9% and 14%.
- **What the left-over part adds to predicting other labels** beyond FreeSurfer, scanner, age and sex (labels with their 95% interval above 0; other people's codes: 0 of 150 for every code):

| Labels | regions | whole brain, contrastive | autoencoder |
|---|---|---|---|
| white matter from the diffusion scan (100) | 35 | 21 | 26 |
| hippocampal subfields and neighbours (14) | 3 | 3 | 1 |
| cognition and diagnosis (12) | 1 (delayed logical memory, +.021 [.000, .043]) | 0 | 0 |
| blood, spinal fluid, PET (11) | 0 | 0 | 0 |
| prognosis (2) | 0 | 0 | 0 |
| vascular and personal (10) | 1 (ethnic background, +.14 [.09, .19]) | 1 | 2 |
| white matter lesion volume (1) | 1 (+.023 [.007, .038]) | 0 | 0 |

  Largest: left superior corona radiata FA +.20 [.10, .30] beside .26 from the covariates; left posterior corona radiata FA +.17 [.09, .26]; right BA36 (perirhinal cortex) +.15 [.08, .23]. Over the
  white matter labels the median gain is .03 (regions) and .02 (both others), beside .30.
- **Reading:** the codes hold anatomy that FreeSurfer's numbers don't, mostly in white matter. No sign of anything extra about the disease; with 69 to 137 new people for the fluid and PET labels a
  small link could be missed. This fits stage 159 (no marker information beyond FreeSurfer, age, sex, APOE4 and scanner).
- **Cautions.** A quick look: no frozen rules, 150 labels without a correction for their number. Both scans are from one visit and lined up with each other, so part of the shared left-over can be head
  position, lining up, or scanner differences without a label. Contrastive training keeps what two scans share, so its larger share than the autoencoder's is partly by design, and no proof that its code
  is more useful (the autoencoder has more white matter labels than the whole-brain contrastive code).
- Sent to Natalia at 21:36 GMT with a chart (project files, mock-review/quick-look/; the chart shows the first run: 29/33/38, 40/32/28, 27/12/61). In that message "35 of 100" is the diffusion row.

## Is it only because the code saw the FLAIR scan? (Natalia, 27 Dec, 21:46 GMT; `scan381.py`, `back/scan.json`, 21:48 to 21:58)

"couldnt this just be a by product of the fact that we now have flair info?" FreeSurfer's measures come from the T1 scan alone; the label check above used the code of both scans. So the same check again
with one scan's half of the code (512 units), and with lesion volume measured on FLAIR (UC Davis) taken out as well. The both-scans numbers repeat the ones above to 1e-15. DTI measures (of 100, 177 new
people, first run of each code) with their interval above 0, and the median gain over the 100:

| Code | T1 half | FLAIR half | both | lesion volume out too: T1 half / FLAIR half / both |
|---|---|---|---|---|
| 16 regions, contrastive, 1 mm | **34** (.025) | 27 (.025) | 35 (.029) | 35 / 32 / 37 |
| whole brain, contrastive, 2 mm | 9 (.007) | 28 (.022) | 21 (.017) | 26 / 42 / 39 |
| whole brain, tuned autoencoder, 2 mm | 6 (.006) | 24 (.015) | 26 (.020) | 13 / 21 / 35 |

- Best code: **no.** T1 alone does as well (over the 35 measures, median gain .052 against .056; largest +.19 [.10, .27] against +.20), and it is not lesion volume. 29 of the 35 are clear with T1 alone.
- Whole-brain codes: **mostly yes**, FLAIR carries most of it.
- Other people's codes: 0 or 1 of 100 everywhere. Hippocampal subfields: regions 3 of 14 from T1 too, but 1 of 14 once lesion volume is out (fewer people, 165 both times), so that part is weak.
- The T1 network was trained to match FLAIR, so FLAIR may have taught it what to look for (checked below: no sign of it). The regions also have finer scans (1 mm) than the two others, so this is no comparison of losses.

## Did matching T1 to FLAIR teach the T1 network this? (`match381.py`; written 27 Dec, 22:06 GMT, before the result)

Natalia, 22:03 GMT, on the caution above: "that does seem like a plausible explanation. what do you suggest we do with this information?" Suggested: check it first on saved codes, then one sentence and a
small table in the appendix. The region autoencoder of stage 352 (Ap, seed 42) has the regions, scans, network and step of the contrastive region code (F16, seed 42) and was never trained to match the
two scans.
- **What counts:** with the T1 half alone, the mean gain over the 100 DTI measures (share of each measure, beyond FreeSurfer, scanner, age and sex) is larger for F16 seed 42 than for Ap, with the 95%
  interval over the new people above 0: matching helped. Interval holds 0: not shown. Below 0: the reverse.
- Beside it, with three runs each: the whole-brain pairs that differ only in the loss (1 mm: R1e and P1e; 2 mm: Se and Qe), and the FLAIR half and both halves. One pair of region runs only, so whatever
  comes out is a hint and not a claim. Still a quick look: 100 measures, the same 177 new people.

**Result (22:06 to 22:07 GMT, `back/match.json`): NOT SHOWN. Matching is not what teaches it; regions are.** Mean gain over the 100 DTI measures from the T1 half alone: contrastive regions (F16 seed 42)
.032, region autoencoder (Ap) .030, gap +.001 [-.009, .011]. With both halves the autoencoder is ahead by .013 [.002, .023].

| T1 half alone | DTI measures clear, of 100 (runs) | mean gain (runs) |
|---|---|---|
| 16 regions, contrastive, 1 mm (F16) | 34, 30, 24 | .032, .033, .029 |
| 16 regions, autoencoder, 1 mm (Ap) | 29 | .030 |
| 16 regions, contrastive, 2 mm (ER) | 27, 21, 36 | .033, .029, .035 |
| 16 whole-brain networks, contrastive, 2 mm (W16) | 3 | .012 |
| whole brain, contrastive, 1 mm (R1e) | 9, 13, 18 | .017, .012, .018 |
| whole brain, autoencoder, 1 mm (P1e) | 10, 11, 8 | .011, .012, .009 |
| whole brain, contrastive, 2 mm (Se) | 9, 12, 11 | .014, .013, .016 |
| whole brain, autoencoder, 2 mm (Qe) | 14, 7, 11 | .011, .010, .009 |
| whole brain, tuned autoencoder, 2 mm (T40) | 6, 3, 3 | .010, .008, .004 |

- **Only the loss differs, T1 half:** regions +.001 [-.009, .011]; whole brain at 1 mm +.005 [-.002, .012]; at 2 mm +.004 [-.005, .014]. None is clear.
- **Regions against the whole brain, T1 half:** at 1 mm (F16 - R1e) +.016 [.006, .026]; at 2 mm against sixteen whole-brain networks (ER - W16) +.020 [.010, .031]. FLAIR half +.014 [.003, .024] and
  +.013 [.000, .026]. Finer scans make no difference (F16 - ER -.001 [-.009, .008]).
- Other people's codes: 0 to 2 of 100. Intervals: people only.
- Reading: splitting the brain into regions keeps white matter information that FreeSurfer's measures and whole-brain codes miss, whichever loss trains it. A hint: one region autoencoder, the rows against
  regions were beside the question, no frozen rules. Told Natalia at 22:08 GMT, with the earlier explanation taken back.

## Do FreeSurfer's measures win stage 380 only because every missing confounder was one of theirs? (`outside381.py`; written 27 Dec, 22:20 GMT, before the result)

Natalia, 22:17 GMT, on stage 380's result (the other FreeSurfer measures leave 40% of the bias, our best code 60%): "could that be because our code isnt actually neccessarily a description of the
freesurfer volumes?" The same bias test (`ways323.estimate`: 100 made-up studies a measure, scored on new people, gentler adjustment counts, usual beside), with missing confounders that FreeSurfer did
not make: the 100 DTI measures. Adjusted for: the 245 single FreeSurfer measures, or our best code (F16, both scans, three runs). In the same people, so with the same number of people to learn from,
stage 380's own question again (each FreeSurfer measure from its list in way A, or from the code).
- **Gap** = bias left with the code minus bias left with the list; above 0: the list is better. Means over the 100 DTI measures, and over the four families of FreeSurfer's own measures. Middle of three
  runs; intervals from new people and runs drawn again, as in stage 380.
- **What counts.** YES, that is the reason: on the DTI measures the list is not ahead (the gap's interval holds 0 or lies below it). PARTLY: the list is ahead there too, but by less than on its own
  measures (interval of the difference between the two gaps above 0). NO: neither.
- Beside it: the T1 half of the code alone (FreeSurfer saw only T1); the list and the code together; and four other groups of measures from outside FreeSurfer (hippocampal subfields by ASHS, lesion
  volume by UC Davis, cognition, fluids and PET), each in its own people.
- Check: hippocampus volume, left and right, repeats stage 371's saved numbers.
- Still a quick look: one saved set of codes, 100 measures that move together, one group of new people.

**Result (first part, 22:21 to 22:40 GMT): YES, by what counts above, and the order turns around.** (Table and the rest below, once the jobs are done.)

### Is that lead for white matter only the scanner? (`scanner381.py`; written 27 Dec, 22:42 GMT, before its result)

DTI measures differ between scanners, and our code may recognise the scanner better than FreeSurfer's volumes do. So the same test on the DTI measures with scanner, site and protocol columns, the five
brain-mask numbers, age and sex adjusted for in both arms (`rest380.estimate`: those columns first, then the list or the code with the share that the fitting people choose). People who have all of these.
- **What counts:** the code still leaves less bias than the list, mean over the 100 measures, interval above 0: the lead HOLDS. Interval holds 0: NOT SHOWN. Below 0: TURNS.
- Beside it: how much of each measure the list and the code add beyond those columns (R2), and the T1 half alone.

### Does adding our code to FreeSurfer's list still help with the scanner adjusted for? (`added381.py`; written 27 Dec, 23:04 GMT, before its result)

`outside381.py` found that the list and our code together leave less than the list alone on the DTI measures (.338 against .399). The same question with scanner, site, protocol, brain mask, age and sex
beside the list in both arms (one block, every column of the same size; then the code with the share that the fitting people choose). Same 641 people.
- **What counts:** the gain's interval above 0: it HOLDS, and it counts from .02 on. Interval holds 0: NOT SHOWN.
