# Stage 431: results (third scoring, 29 Dec 2026, read 15:16 GMT; bias 15:27; second program agrees)

NOTES.md holds the frozen rules, `third/NOTES_third.md` the repaired scoring. The first and second scorings (penalty formula at fault) do not count.

- 1,354 AMIGO people, 146 volumes, 1 mm networks. Rule 1 THE NETWORKS LEAD: HOLDS. Rule 2 THE CODE HIDES IT: HOLDS. Rule a: FAILS (inside, third pair .0135 of .015; its codes half had been seen before). Rule b: HOLDS.
- 8 mm layer: contrastive .429, autoencoder .378, untrained .332; lead +.051 [.044, .060], in each of the four studies. Codes .346, .324, .139; lead +.022 [.014, .030].
- Bias left, gentler: .316, .347, .403 inside; codes .400, .404.
- **Wording:** "than an autoencoder trained with the same settings". The autoencoder here is the plain one; at 2 mm the tuned one closes the lead inside (stage 432). None exists at 1 mm.
- **Not usable:** the lines "together" (inside .402, small-match code .402, both .322). The project assistant's explanation, tested by it on made-up data, not by us on the real numbers: `together()` in score431.py keeps directions without spread (the four study means) with eigenvalues near 1e-16, which `kernel_of()` drops below 1e-10 of the largest. At the smallest penalties 1 - own - leverage then falls below 0, and nothing checks it.
- `after/lead-amigo.csv`: a row for each volume and place.
