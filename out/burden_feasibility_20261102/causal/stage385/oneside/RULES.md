# Does the contrastive code leave out what only one scan shows, while its network still sees it?

From the project assistant's note, 29 Dec 2026, 13:05 GMT, word for word. Saved here at 13:08 GMT, before any of these readings.

Question: does the contrastive code leave out what only ONE scan shows, while its network still sees it? In the simulated brains we know both: the seven factors, which both looks show, and each scan's own contrast and its own shift in brightness, which the generator draws anew for each scan.
Networks and people: exactly those of the last reading (five contrastive networks with codes of 10 units, the five autoencoders with the same shifts and turns, untrained starts, 1,000 newly simulated people, same reader and folds, same code, same third convolution averaged in 256 boxes).
Targets: (1) the scan's own contrast factor, (2) its own shift in brightness, after the cut at their limits. Each scan is read from its own features (T1 from T1, FLAIR from FLAIR). "One-scan part" = mean R2 of the two targets over the two looks.
Rule a, "THE NETWORK SEES IT, THE CODE DOESN'T SAY IT": the contrastive network's inside reads the one-scan part at .60 or more, AND its code at least .30 less than its inside, in 5 of 5.
Rule b, "THE AUTOENCODER'S CODE SAYS IT": the autoencoder's code reads the one-scan part at least .20 better than the contrastive code, in 5 of 5 pairs.
Shown beside, no rule: each target and look alone, the untrained starts, the last convolution, and the share of the noise level if the generator draws one per scan.
Not blind to: the seven factors (.90 / .88 / .81 inside, .89 / .67 / .10 in the code).
Checks: shuffled people must read nothing; if the numbers drawn by the generator can't be rebuilt exactly from the seed (test: draw one person's scan again and compare it with the saved one), stop and tell me instead of guessing.

## How (chosen before any reading)

- Drawn numbers: `z_style_v1`, `z_style_v2` of the generator, person by person from seed 385042. contrast = clip(z[0], -1, 1), brightness = clip(z[1], -1, 1) (the renderer's own cut), noise = |z[2]| (the noise level is .01 + .05 |z[2]|).
- Gate R: the content numbers drawn again must equal the saved `test_zc.npy` for every person exactly, and five people's scans drawn again must equal the saved half-precision scans bit for bit (both looks).
- Reader, folds, layers: `inside385.py`'s functions, imported. All three layers in one pass.
- Gate C: codes equal stage 385's saved ones (within .01 SD); the seven factors read again from the same products must give the last reading's saved predictions (R2 within .001).
- Shuffled: the same targets given to other people (one fixed shuffle); every mean must lie below .02.
- Rule a's two halves must both hold in each of the five networks.
