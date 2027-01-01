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
