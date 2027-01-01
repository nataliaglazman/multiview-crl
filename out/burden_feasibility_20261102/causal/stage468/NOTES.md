# Stage 468: a shared content code, a separate style code, and a decoder that uses both (2 mm, whole brain, a pilot of one seed)

**Asked by Natalia**, 30 Dec 2026, 10:57 GMT: "Can we also train a model that aligns the content and separates the style codes and then reconstructs using both?" The design is Claude's (the project's thread), not Natalia's. Rules written before any training; the time is in `frozen_at.txt`.

## The two networks (seed 42, 20,000 steps)

Recipe: stage 333's (contrastive) and stage 344's (autoencoder): whole 2 mm scans, 512 numbers a scan, one network per scan type, one T1-FLAIR match, look-alike batches of 32, moves of up to 3 mm and 3 degrees. Its two saved networks of seed 42 are the references: same start, same batches rule, same steps, one with the match alone and one with rebuilding alone. (The newer networks with small matches are not used: their autoencoder needs a weight that is steered during the run.)

- **S, content and style.** Content c is the 512 numbers. Style s is 32 numbers from a second linear layer on the same last features. T1 and FLAIR match on c only. One decoder per scan type (stage 144's) takes c and s and makes two pictures: from the scan's own c and s, and from the OTHER scan's c (same person) with its own s. Both must give the scan's own clean, unmoved picture; the two errors are averaged.
- **Kept apart (S):** squared correlations over the batch between each style number and the 512 content numbers of the same scan, and between the T1 and the FLAIR styles; only what exceeds chance for 32 people, 1/31, counts, style number by style number. A style number pays if its spread falls under half of the starting mean.
- **R, the control.** The same match, and c alone rebuilds its own scan. No style, no exchange, no penalty.
- **Weights,** set once at step 1 and then fixed: the rebuilding weighs as much as the match there (stage 206's rule). In S so do the penalty's plain squared correlations, with chance left in: with chance taken out the starting value can be almost 0 and the weight without bound (639 in the first test on made-up scans, before any real training). No tuning.
- At most 4 GPU hours for both (S 8,500 s, R 5,900 s, over all starts).

## Reading

People, folds and reader as in stage 462: 982 people, scored on the 272 whom no network trained on; 1,000 resamples of these people, the same ones for every code. **One seed, so an interval covers people only, not training luck.** Codes at step 20,000. P is plain contrastive (333), A the autoencoder (344).

**1. Reading.** R2 of the 253 measures (four families alike) from c of both scans, S minus P. BETTER: at least +.015 with the interval above 0. WORSE: at most -.015 with the interval below 0. ABOUT THE SAME: the interval lies within .015. Else CAN'T TELL. The same words for the faintest third (64 measures), for R minus P and S minus R, and against A. Own parts: described.

**2. Is style out of c?** Three numbers, S against R and against P:
- how well a made-up brightness curve is read from the changed scan's code, and how well a head move is (stage 420's test, the same changes; R2, mean of T1 and FLAIR). LESS: at least .05 lower, interval below 0. MORE: the reverse. ABOUT THE SAME: interval within .05. Else CAN'T TELL.
- the T1-FLAIR match on new people: the share of one scan's code that ridge predicts from the other's, out of fold within the 431 people the network did not train on, both ways averaged (stage 188's measure). CLOSER: at least +.03, interval above 0. LOOSER: the reverse. ABOUT THE SAME: interval within .03. Else CAN'T TELL.
- STYLE IS OUT, against R: CLOSER, and the brightness curve LESS or ABOUT THE SAME. KEPT AS CLEAN AS PLAIN: against P neither LOOSER nor MORE of the curve. Anything else is reported as it comes.

**3. Does anatomy hide in s?** R2 of the 253 from s alone (both scans), and c with s against c alone (s weighs as much as c). ANATOMY HIDES IN STYLE: s adds at least .015, interval above 0. It does not show: the interval's top is under .015. Else CAN'T TELL. Beside it: c with the style of other people. Also site, scan protocol, study phase and field strength ("the scanner") read from s and from c.

**4. Does the decoder use both?** Rebuilding error of the 431 new people when s, or c, comes from another person (three others each), as a share of the own-number error. USED: at least 5% more, interval above 0. For both scan types and both codes: USES BOTH.

**5. Bias left,** the gentler and the usual adjustment, S, R, P, A: described only.

**What one seed can decide:** only whether seeds 1 and 2 are worth running, not whether the idea works. WORTH TWO MORE SEEDS if 4 says USES BOTH, 1 is not WORSE (253 measures, S minus P), and either 1 is BETTER or 2 says STYLE IS OUT against R and KEPT AS CLEAN AS PLAIN. Otherwise NOT WORTH IT AS IT IS. No second try with other weights is made here after seeing the results.

## Gates (if one fails, nothing is read)

The run is its partner's (stage 333, seed 42) but for the new terms, with the same held-out loss before training (.002); finite losses, 11 evaluations; the changed scans are stage 420's; the codes computed again are the exported ones; people are stage 384's; the readings of P and A come out as saved (.0001); a shuffled code reads under .03.

## Plain explanations, named before the results

1. **Squared error on pictures favours loud patterns.** The match falls to nearly 0 on training people, so the rebuilding may come to rule the training, and c may turn into the autoencoder's.
2. **The exchange can be paid by averages:** a decoder can learn to use only what both contents give, which is the wish, or lean on s for the rest, which puts anatomy into s.
3. **The penalty is blunt.** With 32 people and 512 content numbers it sees only straight-line links that many content numbers share. Anatomy held by few content numbers, or in curves, can sit in s unpunished.
4. "What only one scan shows" is not the same as "style": real anatomy that one scan alone shows belongs in s by this design.
5. The same 272 people have judged many stages. One rule-set weight each; a miss may be the weight.

**Expected (Claude in the project's thread, before the results):** c reads about level with plain contrastive (.26 to .28), because squared error on pictures favours loud patterns; cleaner content than R; some anatomy leaking into s.
