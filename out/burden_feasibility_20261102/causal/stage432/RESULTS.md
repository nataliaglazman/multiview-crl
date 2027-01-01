# Stage 432: results (29 Dec 2026; second program agrees since 15:28 GMT)

NOTES.md holds the frozen rules. The first run of the second program differed because of its own fault (means not taken out again after the cut).

- **IT IS THE MATCHING:** 8 mm layer, contrastive .309, paired autoencoder .240; +.069 [.059, .081], three of three.
- Plain autoencoder .246, untrained .256: neither ordinary autoencoder reads better than the start.
- **But the tuned autoencoder (stage 353, no pairs) reads .303 there:** contrastive minus tuned +.006 [-.002, .014] (described; only the first program read it). In the codes the lead stays: .266 against .238, +.028 [.008, .044].
- Draft of the next test, tuned against tuned: stage 437.
- `after/lead-paired-ae.csv`: a row for each measure and place.
- Bias left (described; nothing adjusted .633; one program only): 8 mm layer, gentler: contrastive .380, tuned autoencoder .384, plain .422, paired .427, untrained .428; usual .460 .464 .487 .489 .486. Contrastive leaves less than paired by .047 [.039, .056] and plain by .043 [.036, .049], than the tuned one by .004 [-.000, .008]. Codes in `../stage437/RESULTS.md`.
