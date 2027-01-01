# Which story is the strongest? (29 December 2026)

Asked by Natalia, 29 Dec: "Can we reorganise all the results and actually decide which story is the strongest". An internal note: stage numbers are in brackets.
Nothing was run for it. Numbers are from the saved result files and stage notes. Where a claim had no rule written beforehand, it is marked *described*.

## The choice

**Contrastive training keeps what it needs to tell people apart, not everything the two scans share. What it leaves out biases causal estimates by a predictable amount. More local training brings part of it back.**

Working title: *Shared is not enough: what contrastive representations leave out, and what it costs a causal estimate.*

Why this one:
1. It is a general rule, not one failure at one code width. The matched-width result becomes one case of it.
2. Its reason was tested by changing only the cause, and passed its rule (387). It holds in two unrelated kinds of image.
3. It does not need contrastive to beat every other method. The other stories do, and lose there.
4. It is your own arc of 21 December (factors get lost, that hurts causal estimates, regions can recover them), with the reason added.

## The results, sorted by claim

R² = share of a measure's variation that a reader predicts in people it was not fitted on. "Kept" = own part read at .40 or more from both scans.

### Claim 1. Shared factors are missed, although theory says they should be there. STRONG

| evidence | result | rule beforehand? |
|---|---|---|
| Plain contrastive loss at the width the theorem asks for (110) | all seven factors kept in 0 of 10 runs | yes; the curved reading was described |
| Our stronger recipe, same width (76, 116); two spare units | 6 of 10; 15 of 15 | yes |
| Faint spot, whole simulated brain, 50,000 steps (326) | 0 of 20 at 11 units, 0 of 10 at 128 units; the other seven factors kept in all 30 | yes |
| The same spot at full strength, matched width (351, 296) | 10 of 10, against 2 of 10 when dimmed | yes |
| Drawn landscapes, disc and stripes at 2% contrast (341) | 0 of 10 each at 50,000 steps; label-trained networks find both | yes |
| Real scans, no brain atlas used (388, version 2) | the whole-brain code predicts .17 to .19 of what a second set of region networks predicts from the other scan | yes; version 1 failed its safety test |
| Real scans, second check without labels (418) | simple local detail adds .034 / .032 of R² beside the code when predicting the other scan, 431 new people | yes |

### Claim 2. The reason: a factor is learned when the match needs it. STRONG IN DRAWINGS, SUPPORTED ELSEWHERE

| evidence | result | rule beforehand? |
|---|---|---|
| **Same first pictures; only how many factors the pair shares changes (387)** | faint factor kept in 40 of 40 runs when four factors are shared, 10 of 20 when eight are (50,000 steps); earlier in all four comparisons, p < .0001; spare units do not explain it | **yes, passed** |
| Code twelve times wider (326) | does not bring the spot back, so a full code is not the reason | yes |
| 512 units, simulated brains (413) | the spot is read early (.19 to .25 from T1 at step 2,000) and is gone by step 12,000, while the match keeps improving | *described* |
| Real scans: what the match loses if one measure is left out (418) | middle measure of 253: 0% of the loss; 248 to 250 of 253 under 1%, in 3 of 3 copies | yes, but weak: any one measure is a small part of 512 numbers |

### Claim 3. The loss has a price in causal estimates, and its size can be predicted. STRONG

| evidence | result | rule beforehand? |
|---|---|---|
| Simulated brains, a lost linked factor (303) | bias .132 against .068; .080 comes from the lost factor, the formula says .084 | yes, passed |
| Drawn landscapes (341) | +.05 of bias for either factor; the formula holds | yes, passed |
| An easy cue crowds out other factors (307) | bias .114 against .053; the formula says +.068, found +.061 | yes, passed |
| Real scans, one confounder, 84 measures (304) | average miss .020 | yes, passed |
| Real scans, five confounders at once (365) | average miss .017 to .027 | yes, passed |

The formula: bias left = bias with no adjustment × share of the confounder the code cannot predict. It holds with the usual adjustment, not the gentler one. It is close to the textbook
omitted-variable formula. Say so, and claim the test on learned codes, not the formula.

### Claim 4. More local training brings part of it back. PARTIAL: this is the part to word carefully

| evidence | result | rule beforehand? |
|---|---|---|
| A region placed on the spot, simulated (302) | spot kept in 7 of 10 against 0 of 10; bias .093 to .049; a second whole-brain code repairs nothing | yes, passed |
| Two regions fixed in advance (326) | with batches of similar people 4 of 5 against 0 of 10; with random batches 0 of 5 | first part read; **the full 16-region rule was never read** (14 regions not trained) |
| Real scans, 16 regions against whole brain, all 253 measures (371) | .047 and .051 less bias (one scan, both); usual adjustment only .016 and .019 | yes, passed |
| 16 regions against 16 whole-brain networks (350) | R² .329 against .298, bias .030 and .037 less | yes, passed narrowly on R² |
| One whole-brain network with 256 small matches, 1 mm (421) | R² .330 against .269 (one match) and .251 (autoencoder); bias .376 against .426 and .428 | yes, passed |

What limits claim 4:
- **512 simple local-detail numbers with no trained network do as well on real scans** (418): R² .319 and bias .368 at 2 mm, repeated on two new splits. At 1 mm they leave .361 against .377 for the regions. This must be in the paper. It supports claims 1 to 3 (the content is there and easy to get) and rules out "our training is the best way to get it".
- Regions and small matches help autoencoders too (352, 420), and small matches work as well with answers from the same scan. So the gain is not from pairing T1 with FLAIR.
- On real scans no region network kept tiny planted spots (345: 0 of 20), and no whole-brain network kept larger ones at the contrast of real lesions (364).
- Which batches work differs between 302 (random) and 326 (similar people). Not explained.

## The other stories, and why not

| story | best evidence | what breaks it |
|---|---|---|
| **Contrastive beats autoencoders** | simulation: complete in 10 of 10 against 0 of 10 (123); still 10 of 10 against 0 of 5 for lesion load with a fairer autoencoder (385); real scans, 8 mm layer +.051 R², 6 of 6 pairs (406) | in the codes, bias lead over a tuned autoencoder +.017 with one scan and none with both (371); small matches cut the R² lead to +.010, interval across 0 (420); the test in new people reads "can't tell" (417) |
| **A new training method (small matches, regions)** | +.061 R² over one match at 1 mm (421) | untrained local detail equals it; a public network reads .409; one day old; the same 272 people |
| **Train wide, then compress** | 28 of 28 complete at the right width (96, 97) | you found it too weak, and I agree: wider codes do not recover faint factors (326) |

Contrastive against autoencoder stays in the paper as a comparison, not as the headline. Wide-then-compress goes to the appendix.

## What a reviewer will attack

1. **"Strong features suppressing faint ones is known."** True: four papers (arXiv 2011.02803, 2106.11230, 2305.16536, 2303.15438). New here: the link to the identifiability theorem, the test that changes only what is shared, and the price in causal estimates.
2. **"Late, not lost."** Partly true: the 2% disc is learned by 600,000 steps in 5 of 5 (341). Always write "not learned within N steps".
3. **"The causal tests on real scans are simulated studies."** True. Real measures, made-up treatment and outcome. Say it early.
4. **"The same 272 people throughout."** True for nearly all real-scan results. The local-detail result has two new splits; the training results do not.

## Do not claim

- that contrastive codes are free of style: 512-unit codes read their own scan's brightness gain at .95 or more in simulation (418);
- that regions "recover" faint features on real scans, only that they read more and leave less bias;
- that the reason (claim 2) is proven for real scans.

## What is still worth running before 14 January

1. **Small matches on the simulated brains where the spot is lost.** I found no such run. If the reason is right, they should make the spot needed and bring it back. Passing gives claim 4 one cure tested in simulation and on real scans. Failing limits claim 4 to regions. Not timed yet; needs rules first and your yes.
2. **The 1 mm codes in about 1,350 new people** (425, drafted; one short job with a graphics card and one without). Add the 512 local-detail numbers to it. Needs your yes.
3. **Not first:** the other 14 simulated regions (326): 70 jobs, about 250 GPU hours, and a preview already points to the answer.

The search for a larger contrastive lead (424 and the rest of 418) does not decide this story. It can go on beside it, but the paper should not wait for it.

## Outline

1. Theory promises all shared content; the loss only pays for what the match needs.
2. What is missed: simulated brains, drawn landscapes, real scans.
3. Why: the shared-factor test.
4. What it costs: the formula, checked in simulation, drawings and on real scans.
5. What helps: regions and small matches, with untrained local detail, the autoencoder and the public network in the same table.
6. Limits.
