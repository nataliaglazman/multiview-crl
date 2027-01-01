# Stage 383: where does contrastive's lead in reading the hippocampus come from? (saved codes, no training)

The user, 28 Dec 2026 05:21 GMT: "Why do you think the hippocampus reading improves"; 05:22 GMT: "Can u do that". The project's assistant wrote the brief and the rules.
**RULES FROZEN 28 Dec 2026 05:24 GMT**, before any code or score: `rules_frozen.md` (word for word the brief's text; checksum in `rules.sha256`).

## What the rules leave open (written 28 Dec 2026, 05:28 GMT, before any score; seen so far: only the saved left and right hippocampus R2 of the earlier stages)

1. **The saved numbers come from the study's curved reader, not from its straight line.** Stages 313, 315, 328, 339 and 352 saved only the curved reader (ridge first, then a kernel on what is left). The brief's .34/.44, .36/.46, .39/.47, .40/.47
   are its means over three runs, and .54/.46 (regions) its mean of left and right. The reader gives a straight-line and a curved reading in the same call. So the gate is: **the curved reading repeats the saved R2 of left and right hippocampus, run by run,
   within .01.** The scores and the verdict use the straight line (ridge, stage 260's 17 penalties, chosen by leaving one person out), as the rules say. How far the straight line is from the saved numbers is shown. The curved reader's
   scores at 512 units and for the regions are shown beside, without a verdict.
2. **People:** the 982 of the study's FreeSurfer table (710 the networks were trained on, 272 not), the study's five folds over all 982, scored on the 272.
3. **H:** log(1 + left + right volume), head size (log ICV) taken out by a line fitted on the 710, scaled on the 710: the study's form for a volume. The sides and the sets come from the study's table, in the same form (thickness without the logarithm).
4. **Near (12 measures):** ST30SV ST89SV (temporal horns), ST12SV ST71SV (amygdala), ST24CV ST83CV ST24TA ST83TA (entorhinal), ST44CV ST103CV ST44TA ST103TA (parahippocampal).
   **Far (12):** volume and thickness, left and right, of the lateral occipital (ST35 ST94), superior parietal (ST57 ST116) and superior frontal (ST56 ST115) cortex: the large region at the top or back of each lobe, chosen by name.
   **General (7):** age, sex, log ICV, total grey matter (ST154SV), cortical white matter (ST152SV), lateral ventricles (ST37SV ST96SV). Total grey matter includes the hippocampus (under 2% of it). A missing age or sex gets the mean of the others; the number is reported.
5. **Joining step:** ordinary least squares on the set and the reading. For each of the five folds the reading of the fitting people comes from five inner folds among them (`default_rng(383)`), so nothing that predicts a person has seen that person's H.
6. **Yardstick:** noise is added to H at 48 levels, 200 draws, the same draws at every level. "Same R2" is matched in every resample: the level at which the copies' own mean R2 equals the code's R2 there. So the intervals hold the doubt in the codes' R2 too.
7. **Own part:** in each fold Near predicts H by least squares fitted on the fitting people; the fitting people's own parts come from the inner folds. (Stage 235's honest form.)
8. **A model's R2 is the mean of its three runs** (the brief's numbers are means). Resamples: the study's 1,000 draws of the 272 people (seed 181) with 1,000 draws of three runs out of three (seed 383), the same for both models, whose runs share seeds. The one region autoencoder is
   not redrawn. The readers and the joining step are not fitted again in the resamples.
9. **"Clearly above 0":** the lower end of the 95% interval is above 0. "Near leaves clearly less than Far": the interval of Near minus Far lies below 0.
10. **Checks.** Blurred copies of what Near predicts of H (the out-of-sample prediction plus noise) are matched to each code's R2 against H; if a code reads H better than Near does, the copy without noise stands for it, and this is reported. |Lead left after Near| at most .01
    at every width. Shuffled: one shuffle of the 982 people per code; every R2 of H, left, right and the own part at most .02. If a check fails, no verdict.
11. **What the words can mean, thought of before:** FreeSurfer's own error in Near makes Near explain less than the true neighbours would; and "lead left" is small when any set already predicts H well, which is why it is held against the yardstick and not against the lead.
