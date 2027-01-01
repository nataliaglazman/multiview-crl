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

## Tests before the job (28 Dec 05:33 GMT; made-up people only)

- `test383.py` (`test383.txt`), five kinds of world, two each: a lead made from the neighbours, from a brain-wide pattern, from the hippocampus's own part, from H itself, and none. The words come out right in all ten, except that the brain-wide lead of one world was too small to be clear
  ("nothing to explain"). Blurred copies of what Near predicts leave at most .003.
- `trial383.py`: the second program (`recount383.py`: own ridge, joins, inner folds and noise) is within .0012 of the first.

## Result (job `burden-s383`, 28 Dec 05:33 to 05:37 GMT, CPU only; read 05:38 GMT; every number in `out/rule.txt`)

**By the rules: NOT EXPLAINED by the neighbours, narrowly. The guess is not supported. And contrastive does not read the hippocampus's own part better.** All three checks pass; 982 people, 272 of them scored, nobody's age or sex missing.

- **Repeats:** the curved reader gives all 56 saved left and right R2 within 1e-6. The straight line gives the same to .003. **Shuffled:** at most .001. **Blurred copies of Near's prediction:** lead left .000 at every width.
- **Near alone predicts .714 of H** (Far .220, General .468).

| units | contrastive | autoencoder | lead | left after Near | yardstick | left after Far | left after General | own part: contrastive, autoencoder, difference |
|---|---|---|---|---|---|---|---|---|
| 512 | .537 | .453 | +.084 [.032, .141] | +.011 [.001, .023] | +.016 [.006, .028] | +.072 [.027, .130] | +.047 [.012, .084] | .055, .074, -.019 [-.047, +.008] |
| 256 | .530 | .438 | +.093 [.041, .150] | +.014 [.001, .029] | +.018 | +.088 [.046, .138] | +.062 [.030, .098] | .056, .062, -.006 [-.037, +.031] |
| 128 | .521 | .423 | +.099 [.043, .161] | +.014 [.001, .029] | +.018 | +.089 [.038, .141] | +.061 [.022, .102] | .054, .072, -.018 [-.051, +.017] |
| 64 | .496 | .404 | +.092 [.024, .164] | +.012 [-.001, .028] | +.016 | +.089 [.036, .149] | +.068 [.030, .111] | .062, .066, -.004 [-.036, +.032] |
| regions (one autoencoder run) | .596 | .509 | +.088 [.036, .143] | +.026 [.010, .043] | +.019 | +.068 [.020, .116] | +.052 [.009, .094] | .106, .083, +.023 [-.015, +.060] |

- **Verdict numbers (512):** left is .71 of the yardstick, lower end .0008; yardstick minus left +.005 [-.003, +.013]. Near minus Far -.061 [-.107, -.023], Near minus General -.035 [-.064, -.007].
- **Sides at 512:** left lead +.064, left after Near +.009 [-.002, .020]: can't tell. Right +.091, +.016 [.000, .033]: not explained. The 64-unit codes: can't tell.
- **Recount** (`out/recount.log`; other inner folds and noise): every number within .009; at 512 lead left .011 again, yardstick .012 (40 draws only), own part difference -.020.

**How to read it (written after the result, no rule)**
- 86% of the lead goes once Near is known. That alone sounds like "the neighbours", but copies that read H itself would lose 81%, because Near already predicts most of H. So the test can hardly tell the two apart: the room between them is .005 with an interval of .016. "Not explained" is not "it reads the hippocampus itself".
- Near leaves less than Far and General, but so would any reading of H, for the same reason. It does not show that the lead is local.
- **Both codes hold little of the own part.** Beside Near, the contrastive reading adds .017 and the autoencoder's .006; blurred copies of H as good as the codes would add about .071 and .055 (worked out, not drawn). So most of what either code reads is what the hippocampus shares with the rest. The rules compare leads only and do not see this.
- The own part read directly shows no lead (nor at any width), while the reading of H keeps a small one after Near. The first is the more direct test of the own part; both differences are small.
- The lower end .0008 could move below 0 with other inner folds; the word would then be "can't tell".
- FreeSurfer's error in Near and in H is in all of this.

**Departures from the rules:** none after a score was seen. The clarifications at the top are from before; the main one is that the saved numbers come from the curved reader, so that one was used for the repeat and the straight line for the scores.
