# Stage 377: what is the extra part of the parcel codes, which measures need it, and in which regions?

Claimed 27 Dec 2026, 18:48 GMT. No training: saved codes, one CPU job. Claude session over SSH for the project thread "Explain contrastive code's extra part".

**The user's words.** 27 Dec 2026: "is there any other analysis we can run to see what that extra part corresponds to? other biomarkers and how it localizes?" After the whole-brain answer (stages 287, 294, 309), 18:41 GMT: "can we see this for the
parcel codes ?" 18:43 GMT, on the card "Send one CPU job to the cluster for the parcel codes' extra part?": "Yes, send it once tested" (one CPU job of about 2 hours on saved codes, after rules are written and tests pass; no GPU, no training).

<!-- RULES START -->
## Rules (27 Dec 2026, before any result of this stage)

### Codes (1 mm, 16 regions, 32 numbers a region and scan, 512 a scan; the same 1,552 people, 1,121 trained on, 431 new)

- **R**: region contrastive, F16 seed 42 (stage 330). **A**: region autoencoder, seed 42, at R's stopping steps (stage 352's Ap). Same network, scans, start and way of choosing batches; the loss (and the decoder it needs) differs.
- **R1, R2**: F16's seeds 1 and 2, for what repeats between runs. There is one autoencoder run, so the autoencoder has no such yardstick.

### The split (stage 294's code, core294.one_part, unchanged)

S = R's code as a ridge map of all 512 numbers of A in the same scan type predicts it, five folds over all people, nobody predicted by a map that saw them. U = R - S: **the extra part**. The mirror swaps R and A.
S + U_g: S with the extra part of region g alone put back.

### Reads

Stage 281's 661 features (253 FreeSurfer measures, whole and own parts; 155 clinical labels with 50 or more new people, scanner and protocol removed), its folds and resamples, with the reader made for region codes (score305.predict_blocks, stage 330's).
R2 on new people, T1 and FLAIR averaged. S + U_g is read on FreeSurfer whole and own, and on 13 labels fixed now: ADAS-13, FAQ, CDR-SB, MMSE, MoCA, RAVLT immediate, lesion volume (UC Davis), DTI mean diffusivity, tau PET (meta-temporal, entorhinal), Centiloid, plasma p-tau217, age.

### Question 1. Does contrastive's lead need the extra part? (506 FreeSurfer features)

Stage 294's rule A with one run: L = M_R - M_A; if its 95% interval is not above 0, "no lead to split". d = M_S - (M_R + M_A) / 2. Interval below 0: **"needs the extra part"**. Above 0: **"does not need it"**. Otherwise "split".

### Question 2. Which biomarkers need it?

For each of the 155 labels: gain = read(R) - read(S); p from gain / (SD of the gain over the 1,000 resamples), two-sided normal. **"Gains"**: Benjamini-Hochberg at 5% over the 155, gain above 0. "Reads by itself": U alone at .05 or more.
The same count for the mirror. Beside it, described: the same correction on stage 294's saved whole-brain numbers (SD = its intervals' width / 3.92).

### Question 3. Where does it sit?

- **Without labels:** for each region g, how well R1 and R2 (all 512 numbers, mean of the two) predict R's 32 numbers there, minus how well A does; ridge, new people, both scan types averaged. **"Holds an extra part"**: .03 or more with its interval above 0, and each of R1 and R2 alone beats A by .03 or more there.
  Regions named this way are called **candidates**: there is one autoencoder run, and a region it learned badly by luck looks the same.
- **With labels:** read(S + U_g) - read(S), 16 regions by 15 targets (FreeSurfer whole mean, own mean, 13 labels), Benjamini-Hochberg at 5% over all 240. Every named region is given with its place.

### Question 4. Do both scan types show it? (stage 309's rule 3)

Out of each region's numbers in R, R1 and R2, T1 and FLAIR alike, take what A's two codes together predict (ridge fitted on training people). Then one run's leftover of a region predicts another run's leftover of the same region, five folds inside the new people:
same scan type (s) and other scan type (x), averaged over regions, run pairs and directions. s below .05: "nothing to test". x at least .05, interval above 0 and x at least s / 2: "both scans show it". x below s / 4: "tied to one scan type". Else "partly".

### Gates: if one fails, nothing is read

1. R's reads of the 506 FreeSurfer features repeat stage 330's saved ones (F16, seed 42, score_r1.json) within 1e-6.
2. S + U = R within 1e-10; every person in exactly one fold; 1,121 and 431 people, the same order in every code.
3. The made-up check passes: an extra planted in two regions is found in those two and in no other, the label it drives gains and is placed only in them, and with no planted extra nothing is named.
4. No subject ID in anything copied back.

### Plain explanations, named beforehand

1. One autoencoder run: what this run missed by luck counts as extra. The run-to-run yardstick is contrastive only.
2. S is linear. Content the autoencoder holds in a bent form counts as extra.
3. R, R1 and R2 share recipe and people; what they share need not be anatomy (position in the window, scanner).
4. Taking the same autoencoder's prediction out of two runs can make their leftovers agree a little (question 4, both numbers alike).
5. Regions share information: a gain placed in one region may be there in its neighbours too.
6. The same 272 people have judged many stages.

### Expected (low confidence)

1: needs it (75%). 2: white matter and cognition gain; fluids and PET at most two of 13. 3: 8 or more of 16 regions hold an extra; the largest label gains sit in the ventricle regions. 4: tied to one scan type (65%).
<!-- RULES END -->

## Changes to the rules, before any real result

27 Dec 2026, 19:17 GMT. Nothing had been submitted and no real result had been seen. The first made-up check failed in all four worlds: the rule of question 3 without labels also named regions with nothing planted (world 1: 11 and 14, gaps .04).
Likely cause: by luck a run keeps some of a region's factors better or worse, and the made-up regions had 6 numbers for 3 or 4 factors. Two changes: (a) a region now also needs R1 and R2 each, alone, to beat A by .03 or more; (b) made-up regions have 12 numbers instead of 6.
Then 20 fresh worlds (seeds 101 to 120, ten with regions 3 and 7 planted, ten with none): 0 of 20 planted regions missed; 1 of 300 others wrongly named (world 116, region 8, gap .040, runs .044 and .036). Not adjusted further.
In these 20 worlds the rule without (a) names the same regions, so the better count comes from (b), not from (a): with one autoencoder run, a region that this run learned badly by luck can still be named.
Same 20 seeds with the old 6 numbers a region, to see what (a) does: 37 of 300 others wrongly named with (a), 48 without, in 16 of 20 worlds; false gaps up to .245, as large as planted ones (.12 to .37). So where a region's numbers are tight, (a) helps little and the size of a gap does not tell a planted extra from one run's luck.

27 Dec 2026, 20:36 GMT, still before any submission or real result: regions named without labels are called "candidates" (question 3), because of the 37 of 300 above. The code is unchanged, so its report still prints "hold an extra part".

## Result (job burden-s377, 27 Dec 2026, 20:36 to 22:08 GMT; all gates pass; `rules.txt`, `biomarkers.csv`, `regions.csv`)

1. **Needs the extra part.** 506 FreeSurfer features: R .213, A .187, S .188; lead +.026 [.020, .034], d -.012 [-.016, -.008]. U alone .002.
2. **10 of 155 labels gain** (mirror 0): lesion volume .401 to .568 (+.167 [.130, .206]), FAQ +.069, CDR-SB +.061, seven diffusion measures of single tracts (corona radiata, internal capsule) +.056 to +.096. 0 of 13 fluids and PET, 0 of 14 subfields, age 0.
3. Without labels all 16 regions are candidates (gaps .20 to .30), so that test places nothing. With labels, lesion volume: right front +.117, left front +.091, left front top +.083, right back top +.036, left back top +.023. The rest is small (at most +.026: ADAS-13, centre).
4. **Partly** on both scans: same scan type .610, other .250.

Limits: one run of each model is split, so the intervals cover people, not training luck; the split is linear; neighbouring regions share information.
Against the expectations: 1 and 2 as expected; 3, eight or more regions right, the ventricle regions wrong (front); 4, "tied to one scan type" expected, "partly" found.

## Split by scan type, looked at after the result (27 Dec, 22:30 GMT; described only, no rule rests on it; one run of each model, no intervals)

The numbers above average the T1 and the FLAIR code. R2 on new people, R / A / S (from `back/score.json`, `views`):

| | T1 | FLAIR |
|---|---|---|
| Lesion volume (UC Davis) | .547 / .234 / .266 | .590 / .551 / .537 |
| Lesion volume (FreeSurfer) | .729 / .281 / .311 | .739 / .687 / .648 |
| The seven tract measures, mean | .445 / .289 / .288 | .425 / .450 / .436 |
| FAQ | .267 / .167 / .173 | .245 / .184 / .201 |
| CDR-SB | .288 / .203 / .219 | .269 / .226 / .216 |
| 155 clinical labels, mean | .242 / .204 / .210 | .234 / .238 / .240 |
| 506 FreeSurfer features, mean | .217 / .202 / .200 | .209 / .172 / .176 |

So most of the lesion and tract gain is contrastive's T1 code holding what FLAIR shows clearly; the autoencoder's FLAIR code reads these nearly as well or as well. FAQ and CDR-SB gain in both scans.
