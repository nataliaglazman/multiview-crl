# Stage 427, results (30 Dec 2026)

1 mm, small matches inside one scan added to the autoencoder (three copies, step 20,000), against the contrastive network with small T1-FLAIR matches (stage 421). ADNI, 272 people, both scans, 253 measures, families alike.

- **Rule: NO EDGE SHOWN.** Contrastive .330, autoencoder .319: +.0106 [.0031, .0182], 3 of 3 copies, below the line of .015, and the interval reaches past it. The second program gives the same (2.2e-16).
- Described: T1 alone +.0171 [.0079, .0276], FLAIR alone +.0262 [.0153, .0372]. Small matches add .069 to the autoencoder and .061 to contrastive.
- Bias left, gentler adjustment: contrastive small .376, autoencoder small .377, 16 regions .377, one match .426, plain autoencoder .428 (nothing adjusted .633). Contrastive small against autoencoder small +.0012 [-.0046, .0063]: level.
- Bias left, usual adjustment: .450, .454, .458, .479, .488. Contrastive small against autoencoder small +.0048 [.0018, .0078], 3 of 3 copies: a very small lead.
- At least halved, of 245 (middle of the copies): contrastive small 39, autoencoder small 42, 16 regions 52, one match 21, plain autoencoder 16.
- 16 regions against autoencoder small: gentler +.0004 [-.0059, .0072], usual +.0040 [.0002, .0083] more bias left.
- Gate B1: stage 421's bias comes back exactly (0). The second program covers the rule, not the bias.

Tables: `after/r2-1mm-ae-small.csv` (253 measures), `after/tests-1mm-ae-small.csv`. The 16 regions' bias is stage 421's.
