# Stage 411: how alike are the inner layers of our networks?

Natalia, 28 Dec 2026, 18:22 GMT: "Question: how similar are the inner layer features?" A description: no pass or fail line. No training; one short CPU job on products between people saved by stages 384, 400, 406 and 408. Measures and choices: the head of `alike411.py`. Written 2026-12-28 18:30:00 GMT, before the job; a first look (`first_look/`, debiased CKA only, plain Python on the login node) had been seen.

- Tests on made-up features pass (`alike411.py test`; the job runs them again first). An earlier way of taking out the ten strongest patterns (learned from the pair compared) wrote a trace of each set into the other; now they are learned from the other networks. `try411.py`: the whole program on made-up products.

## Result (read 28 Dec 2026, 18:36 GMT; `back/alike.json`)

Tests passed in the job; whole-set CKAs equal the separate first look to 4 decimals (a and b, both layers); shuffled people give -.006 and -.003. Debiased CKA, T1 / FLAIR, means over pairs:

| pair | 8 mm, whole | 8 mm, ten out | codes, whole | codes, ten out |
|---|---|---|---|---|
| contrastive with autoencoder, same seed | .945 / .929 | .801 / .802 | .614 / .661 | .532 / .595 |
| contrastive with contrastive | .987 / .979 | .950 / .959 | .921 / .919 | .905 / .902 |
| autoencoder with autoencoder | .989 / .962 | .964 / .917 | .938 / .936 | .884 / .876 |
| contrastive with own start | .950 / .910 | .768 / .730 | .305 / .296 | .147 / .147 |
| autoencoder with own start | .962 / .903 | .819 / .735 | .573 / .522 | .235 / .217 |
| start with start | .979 / .970 | .913 / .898 | .703 / .618 | .378 / .355 |
| T1 with FLAIR: contrastive | .787 | .521 | .829 | .780 |
| T1 with FLAIR: autoencoder | .757 | .520 | .714 | .432 |
| T1 with FLAIR: untrained | .808 | .506 | .554 | .208 |
| regions, contrastive with autoencoder (one pair) | .899 / .835 | .722 / .693 | .733 / .733 | .512 / .505 |
| regions, T1 with FLAIR: contrastive (3) | .770 | .542 | .894 | .769 |
| regions, T1 with FLAIR: autoencoder (1) | .845 | .597 | .871 | .409 |

- At 8 mm everything looks alike, untrained networks too: a high CKA there mostly shows that the networks see the same scans. The two losses are still less alike than two untrained networks; the same seed makes them no more alike than different seeds.
- With the ten patterns out the values fall and the order between a, b and start-start stays. The ten hold 42% / 46% / 25% of the spread at 8 mm (contrastive / autoencoder / untrained).
- T1 and FLAIR: at 8 mm no closer in trained than in untrained networks; in the codes contrastive is much closer (.78 against .43 and .21, ten out).
- **Share predicted: read with care.** The fit uses the 710 people whom the networks were trained on, the score 272 new ones. If a trained network's features differ between the two groups, the shares come out too low. Trained predicting its own start gives negative shares with the ten out (contrastive -.05 / -.12, autoencoder -.46 / -.59), start predicting start +.27 / +.24, which fits that; the cause was not tested. So the unequal directions (ten out: contrastive predicts autoencoder .71 / .69, the other way .43 / .44; contrastive predicts contrastive .68) do not show that one network holds more. Testing it: fit and score inside the 272.
- Not shown: which measures the networks share or hold. Same 272 people as stages 400-408; intervals cover people, not training.
