# Stage 448: causal graphs from the 8 mm layer, the one before the last; contrastive against autoencoder

Rules written 29 Dec 2026, before any number of this stage was seen. Freeze: `frozen_at.txt`.
**Asked:** Natalia, 29 Dec 2026, 19:17 GMT: "can we run causal discovery on the layer before the final one, the one that did the best for contrastive models?" and "and compare it to the equivalent of the autoencoder". The project's assistant wrote the brief (19:20) and changed the measures of part 1 (19:21), before the freeze. Saved numbers, one processor job. No training, no graphics card, no commit, nothing deleted.

## Known before

- **Stage 406**, the same networks and layers, R2 of 253 measures, both scans: 8 mm layer contrastive .321, autoencoder .270, untrained .261; last layer .287, .223, .184; codes .262, .250, .134. Bias left, 8 mm: .034 less for contrastive.
- **Stage 437**, both models tuned, 2 mm: 8 mm layer .310 and .303, codes .283 and .238. **Stage 400**: 16 region networks, 8 mm averages +.062 for contrastive (one pair).
- **Stage 434:** adjusting for a whole code leaves half or more of the false links; which code looks better depends on how many patterns are kept. No real graph differs between networks.
- **Stage 446** (read just before this freeze): with parcels as nodes PC almost never finds the right parcel of a made-up marker (0 to 2% at .16, 177 people), so part 2 is weak from the start; the autoencoder's codes hold far more links that only one scan shows (21% against 3%).
- **The assistant's sums:** share of the false association left about 1 - R2: contrastive .68, autoencoder .73, untrained .74; codes .74 and .75; tuned .69 and .70.

## Networks

Main: stage 406's whole-brain networks, 1 mm, six pairs (seeds 42, 1, 2, 3, 4, 5), each autoencoder at its contrastive partner's step; their six common untrained starts. Layers: code (512 numbers a scan), last layer (13,824), **8 mm layer** (64 channels averaged in 256 boxes: 16,384).
Described only: stage 437's tuned pair (three each) with their untrained starts, code and 8 mm layer; the 16 region networks (contrastive three, autoencoder one, untrained three), code and 8 mm averages.
Numbers are scaled on the 1,121 training people and kept within 20.

## Part 1: the whole layer as one brain node, where the answer is known

**People:** the 219 people no network saw who have FreeSurfer's measures, age and sex. (The brief asked for 311; the other 92 have no measures, so no marker can be made for them.) 177 of them are drawn in each round for the wrong links, as many as the real graph has.
**Made-up markers:** two markers that share one brain measure and nothing else. The measure explains 5, 10, 15, 20 or 30% of each. Measures: **first reading stage 434's seven, second all 253.** 400 rounds (100 for single scans and side readings); the same people and noise for every code.
**Adjusting, all numbers:** each marker is predicted from all numbers of the layer by ridge, with age, its square, sex and "trained on" beside it without a penalty; fitted on the training people and four fifths of the unseen ones, five folds; the penalty by generalised cross-validation inside the fitting people, for each marker and fold. Nothing is taken out of the numbers beforehand but the training people's mean and spread, so stage 431's trap can't arise. The two leftovers are then tested: sum of products over its own spread, two-sided, 5%. Once more with a fit on the unseen people only.
**Adjusting, patterns:** the 30, 60 or 120 main patterns (training people), partial correlation in the same 177 people. Beside each, **as many random numbers**. A drop with more patterns counts as better adjusting only as far as it goes beyond that row.
**True links:** two markers without a shared cause and with a link of 0, 4, 8, 16%.
Both scans side by side is the main reading; T1 alone and FLAIR alone beside it. Rows: contrastive, autoencoder, untrained, FreeSurfer's 253 measures, nothing.

**Main measure:** the share of the false association that is left: the sum over people of the products of the two leftovers, over the same sum before adjusting for the brain, as a ratio of sums over the measures; mean of the five strengths. Beside it the same for the measure itself (1 - R2 beyond age and sex).
**Beside it:** wrong links left, mean of the five strengths.
**Three comparisons, words for each** (all numbers, both scans, seven measures; the 253 get their own word as second reading): (1) 8 mm layer, contrastive minus autoencoder, six pairs; (2) 8 mm layer minus code, for each model; (3) 8 mm layer, trained minus untrained, for each model.
- **BETTER, AND WORTH HAVING:** the main measure's 95% interval is below 0, and at least 5 points fewer wrong links with that interval below 0 too. If it finds true links of 16% more than 5 points less often: BETTER, BUT IT FINDS FEWER TRUE LINKS.
- **BETTER, BUT SMALL:** the main measure's interval is below 0, the wrong links don't pass.
- **WORSE** (it counts / small): the same the other way round. **CAN'T TELL:** anything else.
Intervals: main measure, 2,000 draws of the 219 people and of the pairs, the same people for every network; wrong links, the spread between rounds scaled for drawing 177 of 219, with the spread between pairs. If the trained layer isn't better than the untrained one, what it does is not called learned.
A result far from 1 - R2 is reported either way.

**The whole layer as a node in the real graph** (described): 30 and 60 patterns, both scans, 177 unseen people with Abeta42/40, p-tau217, NfL and cognition; again with PET (136); with site and settings. Stage 434's program. Networks compared by the share of a marker that the brain explains beside the others, stage 434's words (.02, 95%).

## Part 2: 16 parcels as nodes

Each of the 256 boxes goes to the parcel that covers most of it (counts in `boxes.json`); the region networks have their parcels already. Each parcel is cut to 3, 5 or 10 main patterns a scan (training people), T1's and FLAIR's turned into pairs. The number, and at most 2 or 3 other nodes beside a link, are chosen on made-up markers only (stage 446's rule). All patterns are kept, because this layer was never trained to agree between the scans; their agreement is reported. PC, group rule and tests are stage 446's program, unchanged.
Versions: T1 and FLAIR (one scan), average of the pairs; both side by side is a described extra, because it makes false links.
1. How much of the 253 measures the cut patterns still read (stage 406's reader), for every model. If contrastive's lead is gone after the cut, part 2 says nothing about that lead.
2. Made-up markers of one measure or lobe (4, 8, 16%) or of nothing: a right parcel, only others, none. The group rule beside it.
3. Real graphs, described only: 177 unseen people; everybody; with PET; with site and settings. 100 repeats with 80% of the people. No arrows: in stage 446 at most 35% were right.
No winner is declared from real graphs. A missing link is never "no effect".

## Part 3: do links between parcels come from one scan only?

Added before the freeze (the project's assistant, 19:33), because this was stage 446's clearest result: the one-scan part of the links between parcels was 3% in contrastive's final codes and 21% in the autoencoder's.
Stage 446's test unchanged: one-scan part = 1 - (mean strength across the scans) / (mean strength within one scan) over the 120 pairs of parcels, 311 unseen people, age, sex, site and settings adjusted for, 400 repeats with 80% of the people. **Four main patterns a parcel and scan for every network, none dropped**, exactly as stage 446's style test did; so every network supplies the same number, and the agreement between the scans is reported beside it.
- (a) Whole-brain networks, 8 mm layer, six pairs: contrastive minus autoencoder, each minus untrained. **"Contrastive's inner layer is cleaner than the autoencoder's": YES** if the difference is -.05 or below and its 95% interval lies below 0 (people and pairs); the other way round: IT IS WORSE; else NOT SHOWN.
- (b) The 16 region networks, 8 mm layer minus their own final codes. **"Style comes back inside": YES** if it is .05 or more and the interval lies above 0 in each of the three contrastive copies; else NOT SHOWN. Autoencoder (one copy) and untrained described.
- The tuned pair and the same beside the 14 other parcels: described. As in stage 446 the test can't tell style from noise or from biology that only one scan shows.

## Follow-up to stage 446's style test (described only, no verdict)

Added before the freeze (the project's assistant, 19:36). `why448.py`, last in the job; if it fails the rest stands. What is in the part that only one scan shows? The same 311 people, adjustment and four patterns; region networks' final codes first, all 8 mm layers beside them.
- (a) Look of the scan (brightness, grey-white contrast, noise): **left out**, no such measure of each scan is saved; scans aren't read anew. Site and settings are adjusted for throughout.
- (b) FreeSurfer's lesion load (from T1) and its square taken out, in the 219 people who have it, beside two random numbers.
- (c) The first 1, 2, 3 patterns that a scan's 16 parcels share and the other scan doesn't predict (found in training people) taken out, both scans' at once; beside as many random mixtures of the same leftovers and as many random numbers. **This takes one-scan links out by construction, and pushed the made-up people's part below 0**, so only the size beside the random mixtures and the difference between the models can be read.
- (d) T1 and FLAIR apart; neighbours, left-right partners, all other pairs.

## Gates

1. Stage 434's made-up markers (three codes) and its real graph come out again through this program's tables: rates within .002, shares and p within 1e-6, the same links.
2. Stage 406's readings of three 8 mm layers come out again within 1e-4.
3. `again448.py`: leftovers from bordered linear systems and the full hat matrix (at most 1% of markers off by more than 1e-3), the same tests in 99%, the boxes, a parcel's patterns, links by regressions within 1e-6, the main gap from the saved sums.
4. Two markers without a link: linked in .03 to .07 of cases for every code. With people of the layer exchanged at least .97 of the false association is left.
5. Parcels: false links of markers without a cause, a shuffled parcel, all parcels shuffled: at most .07.
6. Part 3: stage 446's one-scan parts of the final codes come out again within .001; its made-up scans were read there.
7. No subject ID in anything that leaves the cluster.
Part 1 is not read if 1, 2, 3 or 4 fails; part 2 is not read if 3 or 5 fails; part 3 is not read if 3 or 6 fails.

## Expected

The assistant: the 8 mm layer leaves fewer wrong links than the code; contrastive 3 to 6 points ahead of the autoencoder, so it may miss the line; the tuned pair level; FreeSurfer far ahead of all; the real graphs can't be told apart. Part 3: contrastive's one-scan part goes from about 3% in the code to 10 to 20% in the layer; the autoencoder's stays at 20 to 25%.
Mine: comparison 1 "better, but small" (65%); layer against code the same word for contrastive (70%), can't tell or small for the autoencoder; autoencoder against untrained can't tell (60%); the patterns' picture depends on their number again (80%); part 2 finds a right parcel in under 5% of cases (85%); part 3: style comes back inside, yes (75%), contrastive's layer cleaner than the autoencoder's, yes (55%).
