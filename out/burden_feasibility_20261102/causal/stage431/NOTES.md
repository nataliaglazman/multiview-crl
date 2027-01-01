# Stage 431: does the lead inside the networks hold in new people?

**Approved:** Natalia, 29 Dec 2026 11:11:00 GMT, chose "Start both, up to 5 GPU hours" on the card "Start the two checks now, with up to 5 GPU hours instead of 4?" (words in `approved.txt`). This is check 1; check 2 is stage 432. Covered here: one export of a few minutes on a graphics card and one scoring job without one. Both checks together have at most 5 GPU hours, repeats included. Nothing is trained. The rules are the project coordinator's (11:06 GMT), made exact here before any inner layer was read in these people.

## Known before these rules (not blind)

- ADNI, 272 people, 253 FreeSurfer measures, averages of the layer with 8 mm cells: contrastive .309 and autoencoder .246 at 2 mm (three pairs, stage 418), .321 and .270 at 1 mm (six pairs, stage 406), untrained .261 at 1 mm. Codes .266 and .247 (2 mm), .262 and .250 (1 mm). The 8 mm layer was picked on these same 272 people.
- AMIGO, 1,354 people, 146 GIF volumes: codes .346 (contrastive, one match) and .324 (autoencoder) at 1 mm (stage 425). No inner layer was ever read in these people.

## What is read

- Networks (1 mm, step 20,000, seeds 42, 1, 2): contrastive with one match (c), autoencoder (a), and their common untrained start (u), rebuilt as stage 406 did.
- **Inside the network:** the layer with 8 mm cells, averaged over the 256 fixed boxes of stage 212: 16,384 numbers a scan. **Code:** the 512 numbers. Described: the layer with 4 mm cells in the same boxes (8,192), and the last layer before the code (13,824).
- People, volumes, folds, draws and R2 are stage 425's, unchanged: both scans side by side, five folds, each study's mean out of numbers and volumes, R2 inside the studies, mean of the 146 volumes with both kinds alike, 1,000 draws of people and copies.
- **Reader:** stage 425's, which is a straight line with a penalty and then a small curved step on what is left. All numbers quoted above come from this reader, so it stays; the straight line alone is printed beside it. A very long set is scaled as in stage 406 (its products count as 512 numbers, single values held at 20 spreads).
- **Penalties:** half-decade steps from 1e-7 to 1e5 (stage 406's wide grid) for every set, codes too. Codes are also read with stage 425's own grid, as a check. How often a penalty sits at an end of the grid is printed for every set.

## Rules

1. **"THE NETWORKS LEAD IN NEW PEOPLE"** if, inside the network, contrastive reads at least .03 more than the autoencoder, the whole 95% interval is above 0, and it is ahead in all three pairs; **and** at least .03 more than the untrained network at the same layer, interval above 0, three of three. Otherwise "NOT CONFIRMED".
2. **"THE CODE HIDES IT"** if that lead over the autoencoder is larger than the lead of the codes, the interval of the difference above 0. Otherwise "NOT CONFIRMED". It is said only together with rule 1: without a lead inside there is nothing to hide (this clause is mine; the difference is printed either way).

Prediction (the coordinator's): a lead of .04 to .06 over the autoencoder.

## Described, in no rule

Each study alone; cortex and inside of the brain apart; T1 and FLAIR alone; the two other layers; the bias left (both adjustments, stage 425's test) inside the network; the straight line alone; and **do they add to each other?** The inside of c beside the code with small matches (n, stage 421) against each of them alone, straight line only: the two parts get their own penalties (the ratio between them, from 1/1,000 to 1,000 in half decades, and the common size are chosen for each volume by the left-out error in the fitting people; "one part alone" is among the choices at both ends).

## Checks; a failed one stops the job

In the export: **E1** the box averages are right on made-up maps; **E2** the people are those of stage 425's table; **E3** ADNI's 156 test people get back stage 406's saved numbers of all four layers for all nine networks, within .001 of a number's spread, before an AMIGO scan is opened; **E4** the AMIGO codes are stage 425's saved ones within the same line; **E5** all finite, and the two scans differ.
In the scoring: **C0** same people, same order, right widths; **C1** codes read with stage 425's grid give stage 425's saved R2 within 1e-6 for every volume and draw (so .346 and .324 come out); **C2** the inside of c42 with people exchanged inside each study reads at most .01; **C3** the same made-up studies as in stage 425; all finite. `recount431.py`, with a reader of its own, must agree on the main numbers within .0005.

## Limits

- Volumes of another program (GIF), not thickness. In ADNI much of the lead sat in thickness, so a smaller lead here is not surprising.
- One layer, picked on other people; one design of encoder. Three copies.
- "Inside" has 32 times as many numbers as the code. The untrained network at the same layer is the fair floor for that, and it is in rule 1.
- The people are not fully untouched: stage 425 read codes of the same networks in them.
- Everything else of stage 425's limits (scanners inside a study, healthier people).

Files with one row a person stay on the cluster; group results in `back/`, among them one CSV with a row for each volume.
