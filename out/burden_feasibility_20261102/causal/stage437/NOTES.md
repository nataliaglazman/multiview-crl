# Stage 437: is contrastive still ahead inside when both are tuned? 

**Status:** rules written 29 Dec 2026, asked for by the project's assistant (15:31 and 15:33 GMT), before the tuned contrastive networks' inside was read. **One job, only after Natalia's own yes** (card "Read our tuned contrastive networks inside too, as the fair comparison?"; the words of the answer will stand in `approved.txt`). No second try if it fails.

## Question

Stage 432 found (described lines, second program not run on them): inside the 2 mm network, contrastive (stage 333) reads .309 and the tuned autoencoder (stage 353) .303; +.006 [-.002, .014]. The plain autoencoder reads .246. But only the autoencoder had been tuned there. The fair partner is the tuned contrastive network (stage 404's T). Is it ahead of the tuned autoencoder in the layer with 8 mm cells?

## Networks (all saved; nothing is trained)

Seeds 42, 1, 2 each; 2 mm; 512 numbers; the same 1,121 training people (`bank_n4_96`); none was trained on the 272 people who judge.

| name | stage | batches | learning rate | steps |
|---|---|---|---|---|
| tuned contrastive (T) | 404, set-up D | 64 look-alikes (63 neighbours) | 1e-4 | 20,000 |
| usual contrastive | 333 | 32 look-alikes (31 neighbours) | 1e-4 | 20,000 |
| tuned autoencoder | 353, set-up C | 32 at random | 3e-4 | 40,000 |
| plain autoencoder | 344 | 32 look-alikes | 1e-4 | 20,000 |
| untrained | the common start | | | 0 |

All else is equal by the saved settings: moves (1.5 voxels, 3 degrees), network, weight decay (.01), T1 and FLAIR input, and inside each family the loss.

## Reading

Exactly as stage 432: the 8 mm layer averaged over 256 fixed boxes (8,192 numbers a scan), 253 FreeSurfer measures with the four kinds counting alike, 982 people in five folds, R2 on the 272, T1 and FLAIR side by side, 1,000 draws of people and copies. T's layer is new; the other four kinds' numbers are stage 432's saved files.

## Rule

d = tuned contrastive minus tuned autoencoder, 8 mm layer, both scans:

- **"STILL AHEAD WHEN BOTH ARE TUNED"**: d at least .03, the 95% interval above 0, ahead in three of three pairs.
- **"NO CLEAR LEAD INSIDE BETWEEN TUNED NETWORKS"**: the whole interval is below .03.
- Otherwise **"CAN'T TELL"**.

The answer does not change Check 2's answer (stage 432, "it is the matching"), which is about the same settings.

Described, in one table for all five kinds: 8 mm layer and codes; both scans, T1 alone, FLAIR alone; the kinds of measures; bias left with both adjustments; tuned minus usual contrastive; the lead inside minus the lead of the codes.

## Checks; a failed one stops the job

- **E1** T's networks give stage 404's saved codes within .01 of a number's spread; the same people in the same order; each file names step 20,000.
- **G1** people, measures and folds are stage 384's. The 12 saved files of stage 432, and every older reading compared below, have the checksums in `cluster_checks.txt`.
- **G2** no reading, bias or interval that is not a number.
- **G3** T's seed 42 with the people exchanged reads between -.05 and .01, inside and in the codes.
- **G4** the four older kinds are read again: every reading as in stage 432 (1e-4 for each measure and draw, its own line for older codes), and the means inside .3091 (usual contrastive), .3033 (tuned autoencoder), .2464 (plain autoencoder), .2561 (untrained) within .0005. T's codes read as in stage 404 (1e-4 for each measure and draw; middle copy .283).
- **B1** the bias of the tuned autoencoder's inside and of the usual contrastive code (seed 42) comes out as in stage 432, and that of T's codes as in stage 404 (5e-4); the same made-up studies everywhere.
- **The second program** (`recount437.py`) reads all 15 networks and the exchanged people, inside and codes, its own way. It takes the fitting people's means out as the last step and checks that; it checks that every denominator of the left-out formula is above 0. Readings, gap, interval (.0005) and answer must agree. The first program uses scikit-learn's formula, which does both by itself. It reads both scans side by side, not each scan alone, and not the bias.

## Known before these rules (not blind)

- The inside of the usual contrastive network, both autoencoders and the start (above). Only T's inside has not been read.
- T's codes: .283, usual contrastive .265, tuned autoencoder .235 (stage 404, middle copy). T minus the tuned autoencoder in the codes: +.048 [.026, .067].
- For the first answer T must read about .333 or more inside, that is .024 above the usual contrastive network. In the codes, tuning gave .019. So the second answer or "can't tell" is likelier.

## Limits

- For the first answer T must read about .333 inside, .024 above the usual contrastive network (in the codes tuning gave .019). A "no clear lead" is therefore weak news: it was likely from the start.
- "No clear lead" does not say that they are equal: a lead of up to .03 stays possible.
- "Both tuned" does not mean equal effort: four set-ups with one seed for contrastive, three for the autoencoder, picked on the codes and not on the inside. The autoencoder was trained twice as long and with a three times higher learning rate; contrastive at 40,000 steps, or with random batches at 3e-4, was not trained.
- The 8 mm layer was picked on these same 272 people, for the usual contrastive network.
- 2 mm and ADNI only. Three copies: the interval over copies is too narrow, so the pairs are asked too.

## Bias, described

Bias left with both adjustments, inside and in the codes, for all five kinds. New here: the tuned contrastive networks. The other four come from stage 432's files, which that stage wrote on 29 Dec after these rules were asked for.

## Files

`make_job437.py` writes `job_437.sh`; `export437.py` (stage 432's export on stage 404's networks), `read437.py` (stage 432's reader), `recount437.py`; rehearsals on made-up people: `test_export437.py`, `trial437.sh` with `world437.py`. `go437.sh` sends the one job and needs `approved.txt`. Files with one row a person stay on the cluster; group results come to `back/`, among them `measures.csv`.
