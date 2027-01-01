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


### Is that lead for white matter only the scanner? (`scanner381.py`; written 27 Dec, 22:42 GMT, before its result)

DTI measures differ between scanners, and our code may recognise the scanner better than FreeSurfer's volumes do. So the same test on the DTI measures with scanner, site and protocol columns, the five
brain-mask numbers, age and sex adjusted for in both arms (`rest380.estimate`: those columns first, then the list or the code with the share that the fitting people choose). People who have all of these.
- **What counts:** the code still leaves less bias than the list, mean over the 100 measures, interval above 0: the lead HOLDS. Interval holds 0: NOT SHOWN. Below 0: TURNS.
- Beside it: how much of each measure the list and the code add beyond those columns (R2), and the T1 half alone.

### Does adding our code to FreeSurfer's list still help with the scanner adjusted for? (`added381.py`; written 27 Dec, 23:04 GMT, before its result)

`outside381.py` found that the list and our code together leave less than the list alone on the DTI measures (.338 against .399). The same question with scanner, site, protocol, brain mask, age and sex
beside the list in both arms (one block, every column of the same size; then the code with the share that the fitting people choose). Same 641 people.
- **What counts:** the gain's interval above 0: it HOLDS, and it counts from .02 on. Interval holds 0: NOT SHOWN.

## Results of the checks with measures that FreeSurfer did not make (27 Dec, 22:40 to 23:10 GMT; back/outside_all.json, scanner.json, added.json, overlap.json, refit.json)

Bias left with the gentler adjustment, as a share of the bias with nothing adjusted; the usual adjustment in brackets.

| The missing measure is | people (new) | nothing | the list, 245 FreeSurfer measures | our best code (F16) | list + code |
|---|---|---|---|---|---|
| one of 100 DTI measures | 800 (224) | .612 | .399 = 65% (.450) | .351 = 57% (.424) | .338 = 55% (.405) |
| one of FreeSurfer's own 245, its list in way A | 800 (224) | .634 | .253 = 40% (.315) | .388 = 61% (.474) | stage 380: 37% |
| one of 14 hippocampal subfields (ASHS) | 778 (212) | .544 | .287 = 53% (.342) | .358 = 66% (.417) | .263 = 48% (.328) |
| lesion volume by UC Davis | 920 (256) | .624 | .149 = 24% (.233) | .187 = 30% (.290) | .139 = 22% (.230) |
| DTI, with scanner, site, protocol, age, sex in every arm | 641 (177) | .606, those alone .457 = 75% | .345 = 57% (.395) | .317 = 52% (.389) | see added381 below |

- **Is the list ahead only because the missing measures were its own? YES.** On DTI our code is ahead by .048 [.025, .075], for 90 of 100 (usual .026 [.010, .043]). In the same people the two kinds of measure differ by .182 [.146, .234].
- T1 half of the code alone: .357, ahead of the list by .042 [.017, .068], so FLAIR is not the reason.
- **Is that lead only the scanner? It HOLDS, but smaller:** .028 [.008, .050], 79 of 100; with the usual adjustment .006 [-.007, .020], not clear. T1 half .026 [.003, .049]. The first run of this check (parts_scan) had two brain-mask columns on which only one person differs, and their scaled values ran away; they are left out in parts_scan2, and the average bias moved by .0005 or less, interval ends by up to .0009.
- **Adding our code to the list lowers the bias:** DTI by .061 [.042, .084], 97 of 100 (usual .045 [.034, .057]); subfields .024 [.013, .035]; lesion volume .010 [-.018, .040]; none of ten cognition measures clearly; blood, spinal fluid and PET mostly not clearly.
- **The same with scanner, site, protocol, age and sex beside the list (added381.py):** nothing adjusted .606; scanner, age, sex, list: bias .3452 [.3006, .4002] (57%), usual .4107 [.3605, .4786], R2 .3304 [.2517, .3926]; the code added: bias .3162 [.2754, .3678] (52%), usual .3869 [.3381, .4509], R2 .3777 [.3080, .4352]; gain from adding the code: bias .0290 [.0184, .0436], usual .0238 [.0167, .0326], R2 .0473 [.0332, .0677]; less bias left for 92 of 100. HOLDS.
- **How much DTI overlaps with FLAIR** (Natalia, 22:58 GMT; overlap381.py), R2 of the 100 DTI measures in new people, mean: FLAIR half of our code .326 [.277, .363], T1 half .329 [.282, .364], both .336 [.287, .372], the list .279 [.223, .320], lesion volume alone .137 [.078, .179] (780 people). FLAIR adds .007 [-.001, .018] to T1. It is the overlap with our code, which keeps what both scans share, not with the FLAIR scan itself.
- Second program (refit381.py, from stage 380's refit380): ten of the 100 measures with the list, the code and both agree to 4e-13.
- Natalia, 22:53 GMT: adjusting for FreeSurfer with FreeSurfer is "a pretty bad measure" for a contest. Agreed: a study that has FreeSurfer has all of its measures, so what it lacks is something else. Stage 380's result keeps one sentence in Section 4.5 and Appendix D.7. Its lines in the abstract, step 5 and Section 6 are to be taken out again, as suggestions; stage 380's rules had fixed a clause there, so this placement changed after the result, for the reason above.
- Still a quick look: thought of after stage 380's result, what counts was written before each run, one group of new people, 100 measures that move together.
- Corrections (27 Dec, 23:20 GMT, found by the thread that edits the paper): in back/outside_all.json two groups of people share the label "cognition and diagnosis, 1 measures, ..." and the later one overwrote delayed logical memory. Its own numbers, adding our code to the list: gentler +.026 [-.006, .066], usual +.016 [.006, .028], so with the gentler adjustment none of eleven cognition measures is clear. For fluids, adding our code is just clear for the four blood measures (+.030 [.002, .054]) and for CSF tau (+.093 [.002, .180], 70 new people), both without scanner, age and sex adjusted for. Only the comparisons with "what counts" above had a rule; the gain of .061 without scanner, age and sex had none.

### And the autoencoder on the DTI measures? (Natalia, 27 Dec, 23:28 GMT: "What about the autoencoder? How much bias is left for it"; `auto381.py`, written before its result)

The same test as `outside381.py` on the 100 DTI measures (800 people, 224 new), each code adjusted for alone, both scans and the T1 half: the tuned autoencoder (T40) beside the contrastive code of the
same size and scans (Se, whole brain, 2 mm), three runs each; and the region autoencoder (Ap) beside the region code (F16), seed 42 of each. Nothing trained, scanner not adjusted for.
- **What counts:** T40's bias left minus Se's, both scans, gentler adjustment, mean over the 100 measures: contrastive leaves less if the interval is above 0, the autoencoder if below; otherwise not
  shown. It counts from .02 on. The region pair has one copy each: described only, no verdict.
- Check: F16 seed 42 repeats outside381.py's saved parts on the first five measures.

## And the autoencoder on the DTI measures? (auto381b.py; written 27 Dec, 23:31 GMT, before the result)

Natalia, 23:28 GMT: "What about the autoencoder? How much bias is left for it". The test of outside381.py (one of 100 DTI measures is the missing confounder, 800 people, 224 new) with the tuned whole-brain autoencoder (T40, 2 mm, three runs), its contrastive partner (Se, 2 mm, three runs) and the region autoencoder (Ap, 1 mm, one run), with both scans and with the T1 half alone; then each beside FreeSurfer's list.
- **What counts** (contrastive against autoencoder; stage 371's words, line .02, gentler adjustment): whole brain Se against T40, and regions F16 seed 42 against Ap, both scans. T1 alone, the list and the usual adjustment beside it. One pair of region runs only.
- auto381.py (section above, started 23:30) is a first, separately written program for the codes alone; it stays as a check of this one.

**Result (23:59 GMT)** (`back/auto.json`, `back/stage381_autob1.log`; T40 tuned autoencoder and Se contrastive, whole brain, 2 mm; Ap autoencoder and F16 contrastive, 16 regions, 1 mm)

By the rule: whole brain CANNOT TELL, regions CANNOT TELL (both scans). Beside FreeSurfer's list no difference that counts between any two codes. The region contrastive code leads clearly from the T1 half alone (one run each). auto381.py gives the same means for the codes alone (`back/auto_check.json`; its interval ends for F16 differ slightly, because it has one run of it).

```
nothing adjusted 0.612; list: with FreeSurfer's list; 1587 s
   list alone   bias +0.399 [+0.358, +0.444] (65%) usual +0.450 [+0.401, +0.503] R2 +0.279 [+0.223, +0.320] runs 0.399
   F16-both     bias +0.351 [+0.315, +0.392] (57%) usual +0.424 [+0.378, +0.473] R2 +0.336 [+0.287, +0.372] runs 0.351, 0.352, 0.347
   F16-T1       bias +0.357 [+0.321, +0.398] (58%) usual +0.432 [+0.386, +0.481] R2 +0.329 [+0.282, +0.364] runs 0.357, 0.360, 0.355
   T40-both     bias +0.359 [+0.321, +0.402] (59%) usual +0.444 [+0.397, +0.494] R2 +0.316 [+0.269, +0.353] runs 0.359, 0.357, 0.362
   Se-both      bias +0.369 [+0.332, +0.412] (60%) usual +0.435 [+0.386, +0.484] R2 +0.316 [+0.265, +0.360] runs 0.365, 0.372, 0.369
   Ap-both      bias +0.339 [+0.307, +0.376] (55%) usual +0.407 [+0.363, +0.452] R2 +0.357 [+0.307, +0.396] runs 0.339
   T40-T1       bias +0.410 [+0.363, +0.459] (67%) usual +0.474 [+0.425, +0.527] R2 +0.246 [+0.195, +0.288] runs 0.399, 0.410, 0.414
   Se-T1        bias +0.394 [+0.352, +0.439] (64%) usual +0.447 [+0.398, +0.499] R2 +0.292 [+0.236, +0.336] runs 0.392, 0.394, 0.395
   Ap-T1        bias +0.392 [+0.353, +0.433] (64%) usual +0.448 [+0.400, +0.498] R2 +0.280 [+0.228, +0.320] runs 0.392
   T40-list     bias +0.340 [+0.305, +0.381] (56%) usual +0.408 [+0.364, +0.459] R2 +0.357 [+0.307, +0.401] runs 0.340, 0.341, 0.340
   Se-list      bias +0.344 [+0.309, +0.384] (56%) usual +0.410 [+0.364, +0.459] R2 +0.360 [+0.313, +0.402] runs 0.340, 0.346, 0.344
   Ap-list      bias +0.335 [+0.301, +0.372] (55%) usual +0.391 [+0.346, +0.438] R2 +0.373 [+0.322, +0.414] runs 0.335
   F16-list     bias +0.338 [+0.304, +0.377] (55%) usual +0.405 [+0.360, +0.455] R2 +0.367 [+0.317, +0.409] runs 0.339, 0.338, 0.335
   Se-both against T40-both         bias -0.009 [-0.024, +0.007] CANNOT TELL; usual +0.009 [+0.001, +0.019]; R2 +0.001 [-0.026, +0.025]; first leaves less for 44
   F16-both run 0 against Ap-both   bias -0.012 [-0.028, +0.003] CANNOT TELL; usual -0.017 [-0.028, -0.005]; R2 -0.021 [-0.042, +0.005]; first leaves less for 33
   F16-both against Se-both         bias +0.018 [+0.002, +0.036] CLEAR BUT SMALL, first named better; usual +0.011 [+0.001, +0.020]; R2 +0.020 [-0.004, +0.044]; first leaves less for 80
   T40-both against list alone      bias +0.039 [+0.016, +0.066] REAL DIFFERENCE, first named better; usual +0.006 [-0.011, +0.023]; R2 +0.037 [-0.002, +0.082]; first leaves less for 83
   Se-both against list alone       bias +0.030 [+0.007, +0.055] REAL DIFFERENCE, first named better; usual +0.015 [-0.002, +0.033]; R2 +0.038 [-0.006, +0.080]; first leaves less for 82
   Ap-both against list alone       bias +0.060 [+0.037, +0.086] REAL DIFFERENCE, first named better; usual +0.043 [+0.024, +0.064]; R2 +0.078 [+0.038, +0.123]; first leaves less for 94
   F16-both against list alone      bias +0.048 [+0.025, +0.075] REAL DIFFERENCE, first named better; usual +0.026 [+0.010, +0.043]; R2 +0.057 [+0.021, +0.096]; first leaves less for 90
   Se-T1 against T40-T1             bias +0.016 [-0.006, +0.038] CANNOT TELL; usual +0.028 [+0.018, +0.039]; R2 +0.045 [+0.013, +0.075]; first leaves less for 58
   F16-T1 run 0 against Ap-T1       bias +0.035 [+0.016, +0.053] REAL DIFFERENCE, first named better; usual +0.017 [+0.006, +0.027]; R2 +0.049 [+0.025, +0.075]; first leaves less for 89
   F16-T1 against Se-T1             bias +0.037 [+0.018, +0.057] REAL DIFFERENCE, first named better; usual +0.015 [+0.005, +0.026]; R2 +0.038 [+0.014, +0.066]; first leaves less for 91
   T40-T1 against list alone        bias -0.011 [-0.040, +0.025] CANNOT TELL; usual -0.024 [-0.044, -0.005]; R2 -0.032 [-0.079, +0.019]; first leaves less for 44
   Se-T1 against list alone         bias +0.005 [-0.020, +0.030] CANNOT TELL; usual +0.003 [-0.015, +0.022]; R2 +0.013 [-0.035, +0.056]; first leaves less for 53
   Ap-T1 against list alone         bias +0.007 [-0.018, +0.034] CANNOT TELL; usual +0.002 [-0.016, +0.022]; R2 +0.002 [-0.040, +0.045]; first leaves less for 59
   F16-T1 against list alone        bias +0.042 [+0.017, +0.068] REAL DIFFERENCE, first named better; usual +0.018 [+0.003, +0.035]; R2 +0.051 [+0.013, +0.088]; first leaves less for 87
   Se-list against T40-list         bias -0.003 [-0.013, +0.007] NO DIFFERENCE THAT COUNTS; usual -0.002 [-0.006, +0.003]; R2 +0.003 [-0.012, +0.018]; first leaves less for 47
   F16-list run 0 against Ap-list   bias -0.004 [-0.015, +0.008] NO DIFFERENCE THAT COUNTS; usual -0.015 [-0.023, -0.007]; R2 -0.007 [-0.024, +0.013]; first leaves less for 41
   F16-list against Se-list         bias +0.006 [-0.007, +0.018] NO DIFFERENCE THAT COUNTS; usual +0.005 [-0.002, +0.009]; R2 +0.007 [-0.011, +0.022]; first leaves less for 69
   T40-list against list alone      bias +0.058 [+0.041, +0.078] REAL DIFFERENCE, first named better; usual +0.042 [+0.032, +0.053]; R2 +0.078 [+0.053, +0.109]; first leaves less for 99
   Se-list against list alone       bias +0.055 [+0.039, +0.074] REAL DIFFERENCE, first named better; usual +0.040 [+0.031, +0.050]; R2 +0.081 [+0.054, +0.111]; first leaves less for 98
   Ap-list against list alone       bias +0.064 [+0.046, +0.086] REAL DIFFERENCE, first named better; usual +0.059 [+0.045, +0.074]; R2 +0.094 [+0.062, +0.127]; first leaves less for 97
   F16-list against list alone      bias +0.061 [+0.042, +0.084] REAL DIFFERENCE, first named better; usual +0.045 [+0.034, +0.057]; R2 +0.088 [+0.063, +0.117]; first leaves less for 97
PART DONE
```

## And from T1 alone, together with FreeSurfer's measures? (auto381c.py; written 28 Dec, 00:02 GMT, before the result)

The same test (100 DTI measures, 800 people, 224 new), with the T1 half of each code together with FreeSurfer's list, as a study with only the T1 scan would have it.
- **What counts** (stage 371's words, line .02, gentler adjustment): (1) our best code's T1 half with the list (F16, three runs) against the list alone; (2) contrastive against autoencoder on regions, F16 seed 42 against Ap, both with the list (one run each).
- Beside it: the whole-brain pair Se against T40 (three runs each), and the usual adjustment.
- Known beforehand: without the list, the T1 half of the region contrastive code leads by .035 [.016, .053]; with the list and both scans, no difference that counts.

**Result (00:31 GMT)** (`back/autoc.json`, `back/stage381_autoc1.log`)

```
nothing adjusted 0.612; T1list: the T1 half with FreeSurfer's list; 1654 s
   list alone           bias +0.399 [+0.358, +0.444] (65%) usual +0.450 [+0.401, +0.503] R2 +0.279 [+0.223, +0.320] runs 0.399
   F16-list, both scans bias +0.338 [+0.304, +0.377] (55%) usual +0.405 [+0.360, +0.455] R2 +0.367 [+0.317, +0.409] runs 0.339, 0.338, 0.335
   Ap-T1list            bias +0.351 [+0.315, +0.390] (57%) usual +0.406 [+0.362, +0.457] R2 +0.353 [+0.304, +0.396] runs 0.351
   F16-T1list           bias +0.342 [+0.307, +0.382] (56%) usual +0.408 [+0.364, +0.459] R2 +0.360 [+0.310, +0.401] runs 0.342, 0.343, 0.339
   Se-T1list            bias +0.355 [+0.319, +0.397] (58%) usual +0.415 [+0.370, +0.467] R2 +0.344 [+0.294, +0.386] runs 0.355, 0.357, 0.355
   T40-T1list           bias +0.354 [+0.317, +0.396] (58%) usual +0.419 [+0.372, +0.470] R2 +0.340 [+0.289, +0.386] runs 0.350, 0.354, 0.356
   F16-T1list against list alone            bias +0.057 [+0.038, +0.080] REAL DIFFERENCE, first named better; usual +0.042 [+0.031, +0.053]; R2 +0.081 [+0.055, +0.109]; first leaves less for 98
   Ap-T1list against list alone             bias +0.048 [+0.031, +0.068] REAL DIFFERENCE, first named better; usual +0.044 [+0.033, +0.056]; R2 +0.075 [+0.050, +0.103]; first leaves less for 94
   F16-T1list run 0 against Ap-T1list       bias +0.009 [-0.001, +0.019] NO DIFFERENCE THAT COUNTS; usual -0.002 [-0.009, +0.003]; R2 +0.006 [-0.008, +0.021]; first leaves less for 67
   F16-T1list against F16-list, both scans  bias -0.004 [-0.010, +0.001] NO DIFFERENCE THAT COUNTS; usual -0.003 [-0.005, -0.001]; R2 -0.007 [-0.015, -0.002]; first leaves less for 28
   Se-T1list against T40-T1list             bias -0.001 [-0.013, +0.010] NO DIFFERENCE THAT COUNTS; usual +0.004 [-0.003, +0.009]; R2 +0.005 [-0.014, +0.020]; first leaves less for 40
   Se-T1list against list alone             bias +0.044 [+0.027, +0.062] REAL DIFFERENCE, first named better; usual +0.035 [+0.026, +0.044]; R2 +0.066 [+0.038, +0.093]; first leaves less for 97
   T40-T1list against list alone            bias +0.044 [+0.028, +0.065] REAL DIFFERENCE, first named better; usual +0.031 [+0.023, +0.041]; R2 +0.061 [+0.038, +0.089]; first leaves less for 95
   F16-T1list against Se-T1list             bias +0.013 [+0.004, +0.026] CLEAR BUT SMALL, first named better; usual +0.007 [+0.001, +0.013]; R2 +0.015 [+0.000, +0.031]; first leaves less for 81
PART DONE
```
