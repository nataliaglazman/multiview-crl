# Stage 478: invariance before and after the repair, by the paper's own definition

Written 30 Dec 2026, before any code or number of this stage. The time and checksum are in `written_at.txt`. Natalia, 30 Dec 2026, 18:01 GMT: "Write the rules". **Only the rules are approved. Nothing is run before Natalia says yes.** No training, no cluster job; saved networks, lab PC.

## Why

The draft defines invariance as z1 = z2: a person's T1 code and FLAIR code are the same (Section 2). It then says that the repair improves "on both conditions" (introduction, Section 6.2, Table 5, third contribution; the title of Section 6 is "Restoring Sufficiency Without Giving Up Invariance"). But Table 5 measures only whether a made-up change of brightness or position can be read from a code. Whether the two codes agree after the full repair has never been measured. After fine detail alone they agree LESS than the usual ones (below), so the sentence may be wrong by the paper's own definition.

## Known before (all of it)

**Agreement** = share (R2) of one scan's code that a straight line guesses from the other scan's code; line fitted on new people only, all 512 numbers alike, both ways averaged (stage 474).

| 2 mm, three copies | agreement | with the 710 training people in the fit | number by number | reading of the 253 measures |
|---|---|---|---|---|
| usual contrastive | .605 | .676 | .82 | .266 |
| + fine detail (LD) | .346 | .475 | .66 | .320 |
| + small matches, other scan (RC) | .428 | .473 | .63 | .311 |
| + small matches, own scan (RC, variant) | .435 | .540 | .65 | .321 |
| autoencoder | .392 | .516 | - | .247 |
| untrained | .091 | .126 | .37 | .139 |

- LD after the **alignment step** ("there and back": a line from T1's code to FLAIR's and back, each direction multiplied by its squared agreement; no labels): agreement .640, reading .303. At the usual network's agreement LD reads .307 against .265.
- **Taking the appearance out** (NP, stage 418) from LD: brightness .73 to .07, position .68 to .00, reading .320 to .319. It takes out 47 to 51 of 512 directions, 2.3% of the spread between people. RC own scan: brightness .73 to .01, reading .321 to .316.
- **On moved scans LD reads less than the usual network: .235 against .257 (as they lie: .320 against .266). NP does not change that (.236).** The draft doesn't say so.
- An untrained network reaches .68 (with the training people in the fit) after the alignment step. So agreement alone proves nothing and is always shown beside the reading.
- Autoencoder + LD: reading .310 (three copies); brightness .72 and position .73 (one copy), after NP .09 and .01. The draft has a dash for the position.

So most of the answer can be guessed. New are: agreement after NP, NP on RC with the other scan's answers, NP and alignment together, and three copies of autoencoder + LD.

## What is measured

Networks, three copies each: usual; + LD; + RC other scan; + RC own scan; autoencoder; autoencoder + LD. Described: the numbers LD asks for, without a network (if they can be made from the scans on this PC).
Each of them: (1) as it is, (2) NP, (3) NP, then one trip of the alignment step, (4) one trip alone. NP's directions and the alignment's lines never see a person who is scored or a label.

For each: agreement (main: fitted on new people; beside it with the training people, 64 strongest directions, number by number); the 253 measures (both scans, T1, FLAIR); brightness and position (stage 420's test, own random numbers); the 253 measures on moved scans.
People, folds, reader and draws: stage 474's (272 new people, 1,000 draws of people).

## Questions, for LD (main) and for RC other scan, each with its own words

**1. Do the two codes agree as well as the usual network's after repair and NP?** Agreement of (2) minus the usual network as it is.
- **KEPT:** the interval lies above -.03. **LOWER:** at most -.03, interval below 0, all three copies below 0. Else **CAN'T TELL**.

**2. Does NP raise agreement?** (2) minus (1) of the same network.
- **RAISES IT:** at least +.03, interval above 0, all three copies. **LOWERS IT:** the reverse. **ABOUT THE SAME:** the interval lies within -.03 to .03. Else **CAN'T TELL**.

**3. Are both conditions met after repair, NP and one trip of alignment?** (3) against the usual network as it is.
- (a) agreement KEPT, as in question 1; (b) reads at least .015 more, interval above 0, all three copies; (c) brightness at least .05 lower, interval below 0, all three copies, and position no higher (mean).
- **YES** if a, b and c hold. **NO** if one clearly fails: agreement LOWER; or reads less than .015 more with the interval's top below .03; or brightness less than .05 lower with the whole interval above -.05. Else **CAN'T TELL**.

Row (4) and the usual network with (3) are described: they show what alignment does alone, and what is left of the repair's lead when both sides get the same steps.

## Checks; if one fails nothing is read until it is explained

1. Stage 474's agreement and readings of the five networks it had come back within .002; autoencoder + LD reads as on the cluster within .005.
2. NP made here comes out as the paper's: LD's reading within .005 of .319, brightness within .03 of .07, position within .02 of .00. (Here it is learned from the 783 training people whose scans are on this PC, in the paper from all 1,121.) If this fails, the stage needs a processor job on the cluster, and Natalia is asked again.
3. A second program agrees within .002 and in every word.

## Plain explanations, named before the results

1. **Less agreement is not the same as more appearance.** Each scan shows some anatomy that the other doesn't, and LD asks each code for its own scan's detail. FreeSurfer's measures are made from T1.
2. The alignment only turns directions down. Turning down a code's faint directions without looking at the other scan did nearly the same (.310 against .314, stage 474). It is no evidence for the pairing.
3. NP is taught the very kinds of change it is tested with. It doesn't take out real scanners or movement (stage 471). **Never write that appearance or style is removed.**

## Expected (mine)

Question 1 LOWER (97%), about .35 to .37 against .605. Question 2 ABOUT THE SAME (75%). Question 3 YES (85%), agreement about .64 and reading about .30.

## What the paper will say

Table 5 gets a column "Agreement, R² ↑", three copies in every row, and autoencoder + LD's position.
- **Question 1 KEPT:** one sentence: "The two representations of a participant also agree as well as those of InfoNCE."
- **Question 1 LOWER, question 3 YES:** "Projection removes the sensitivity to the simulated changes, but the two representations of a participant agree less than those of InfoNCE (R² = x against 0.61). A linear map between the views, fitted without labels, restores the agreement (y) at a mean R² of z." With this step the title of Section 6 and "improve on both conditions" can stay. **Whether it becomes part of the method is Natalia's decision:** it is close to the CCA step that they turned down as the method in November.
- **Question 1 LOWER, without the alignment step or with question 3 NO:** Section 6 may not say that both conditions are restored. Title: "Restoring Sufficiency and Reducing Sensitivity to Appearance". Limitations: "By the definition $z^1=z^2$ the repaired representations are less invariant than those of InfoNCE (x against 0.61)." In the introduction and Section 6.2 "improve on both conditions" becomes "encode more of the shared variation and are less sensitive to simulated changes in appearance"; the third contribution becomes "a label-free repair of sufficiency that adds no sensitivity to simulated appearance". The abstract can stay: it claims only the sensitivity.
- **CAN'T TELL:** the numbers, without a verdict, and the wording of the last case.
- **In every case,** in the Limitations: "When a scan is displaced, representations trained with LD predict less than those of InfoNCE (R² = 0.24 against 0.26), and the projection does not change this." The numbers after alignment are added if they differ.

## Cost and limits

About half an hour of this PC's own graphics card and one to two hours of its processor. Three saved networks (weights only) are copied from the cluster. Codes stay in `/data/natalia/stage478` and are deleted after the reading; only group numbers are written here.
Not tested: 1 mm, other studies (stage 479), curves instead of straight lines. The same 272 people have judged many stages.
