# Stage 498: the merged graph (lesions from FLAIR, the rest from FreeSurfer's T1 measures) for the public model's heads and the exact formula

Written 31 Dec 2026, from 18:35 GMT, while stage 496 was running and before any of its numbers was seen. Frozen: `frozen_at.txt`, `frozen.sha256`.

**Asked for by Natalia, 31 Dec 2026, about 18:30 GMT:** "Sure also run that merged graph with lesions from flair and freesurfer from t1", in answer to whether stage 496 may be sent. For our own networks at 2 mm that graph is stage 497. Here it is run on stage 496's codes: the heads on the public model, the exact formula, the 1 mm networks.

## Data (all on the cluster already)

- Stage 496's codes (`adni/stage496/local/code_*.npz`), as they are. Nothing is trained.
- UC Davis's volume of white matter lesions for the very FLAIR scan that we use (`adni/stage173/tables/UCD_WMH_07Dec2026.csv`, the same file as in stage 497), log(ml + .1) less a line on log head size fitted on the training people. 920 of the 982 people have it: 664 for the readers, 256 scored. The method also uses the T1 scan, so it is made mainly, not only, from FLAIR.

## The test

Stage 331's graphs with known links as in stage 497. **Merged graph:** six FreeSurfer measures (T1) and the lesion volume from FLAIR in place of FreeSurfer's lesion measure. Beside it, in the same people: the graph with FreeSurfer's lesion measure, and all eight measures. Both scans; T1 alone and FLAIR alone for C, R, A, n and c. 400 made-up studies, 95% intervals from people and copies.

1. **(main) On the public model, does the recipe's head draw a better merged graph than the plain contrastive head?** Its code (R minus C) and its answers (A minus C, which agree between T1 and FLAIR as well as C does), a word for each. BETTER GRAPH: at least +.05 and the interval above 0. WORSE GRAPH: the same the other way. Otherwise NO CLEAR DIFFERENCE.
2. **Does the merged graph take the network at 2 mm?** n minus N, s minus E (stage 496's question 5). NEEDS THE NETWORK: at least +.05 and the interval above 0. FORMULA DOES AS WELL: the interval's upper end below +.05. Otherwise CAN'T TELL.

**Described only:** the two other graphs, one scan alone, the other versions, links by measure, how well the lesion volume is read.

## Gates. If one fails, nothing is read until it is explained.

1. The same people and values as in stage 497: 920, 664, 256; correlation of the two lesion measures .856597 within 1e-6.
2. n, s and c give stage 497's scores, each copy and each of the three graphs, within .01 (there the codes were made on the lab PC, here on the cluster).
3. Codes given to other people: F1 at most .10.
4. Stage 496 has passed its own gates and its second program agrees.
5. A second program (the lesion volumes read again, another reader, another PC, own intervals): F1 of C, R, A, n, s, N, E in the merged graph within .003, the same words.
6. Nothing that leaves the cluster holds a row a person or a subject ID.

## Limits known now

One measure from FLAIR; 256 people; the same people have judged many stages; stage 496's limits hold here too.

## Expected (mine)

1: R BETTER GRAPH 40%, A BETTER GRAPH 35%, else NO CLEAR DIFFERENCE. 2: n minus N CAN'T TELL 50%, FORMULA DOES AS WELL 45%; s minus E CAN'T TELL 60%. The merged graph says the same as the one with FreeSurfer's lesion measure.
