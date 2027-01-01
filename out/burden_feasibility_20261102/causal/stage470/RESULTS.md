# Stage 470 – 1 mm results

**The 1 mm comparison passed.**

The main score is R² on the 253 own parts, what remains after subtracting five common patterns. Scores average three starts. Both scans were used. The 95% intervals resample people and starts together.

| Outcome | Contrastive | Autoencoder | Local only | Over autoencoder | Over local only |
|---|---:|---:|---:|---:|---:|
| All own parts | 0.1476 | 0.1294 | 0.1428 | +0.0182 [+0.0143, +0.0224] | +0.0048 [+0.0016, +0.0081] |
| Faintest 64 own parts | 0.0872 | 0.0720 | 0.0807 | +0.0151 [+0.0098, +0.0212] | +0.0064 [+0.0028, +0.0102] |
| Whole measures | 0.3481 | 0.3185 | 0.3440 | +0.0295 [+0.0218, +0.0372] | +0.0040 [-0.0003, +0.0077] |
| Bias, gentler | 0.3592 | 0.3792 | 0.3586 | +0.0199 [+0.0144, +0.0258] | -0.0007 [-0.0040, +0.0022] |
| Bias, usual | 0.4388 | 0.4522 | 0.4419 | +0.0134 [+0.0109, +0.0166] | +0.0031 [+0.0013, +0.0048] |

A positive difference favours contrastive. Bias is the absolute bias left in simulated treatment studies, so its sign is reversed for the difference.

The [rule](NOTES.md) requires at least .015 over the matched autoencoder on own parts, a positive lower bound, all three starts positive and a positive mean over local alone. The same 272 people have been scored repeatedly. [Comparison at 2 mm](../stage462/RESULTS.md) · [Recount](back/recount.txt) · [All group results](back/result.json)
