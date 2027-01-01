# Stage 462 – proceed to 1 mm

The contrastive model passed the [predeclared rule](NOTES.md) on 30 Dec 2026. Both programs agreed on [all 76 comparisons](back/recount.txt). Three training starts per model, 20,000 steps each. Both scan types were used for the primary measure. R² measures the share of variation predicted from the codes. An own part is what remains of an anatomical measure after removing five common patterns.

| Outcome | Contrastive | Autoencoder | Local only | Lead over autoencoder [95% interval] | Lead over local only [95% interval] |
|---|---:|---:|---:|---:|---:|
| 253 own parts | .1459 | .1237 | .1420 | +.0222 [.0183, .0264] | +.0039 [.0013, .0063] |
| Faintest 64 own parts | .0967 | .0729 | .0911 | +.0239 [.0181, .0291] | +.0056 [.0020, .0091] |
| 253 whole measures | .3210 | .2976 | .3205 | +.0234 [.0169, .0300] | +.0005 [−.0042, .0051] |

For seeds 42, 1 and 2 the main differences were +.0228, +.0229 and +.0210 over reconstruction, +.0039, +.0045 and +.0033 over local only. The measured ratio of local to global gradient strength after the first 1,000 steps averaged 99.5–99.7% of the target. Held-out local accuracy was 67–68% for reconstruction and 72% for local alone. Each control pair had the same initial neighbours. All three shuffled checks were below zero.

**Interpretation.** Local matching accounts for most of the result. The whole-brain match adds a small amount of independent anatomy over the local task alone. Matching local targets did not remove the lead over reconstruction. The new autoencoder scored .0088 lower on own parts than the older same-movement autoencoder. The gradient schedule changed too. The larger lead comes from the changed comparator. The contrastive model is the same saved one.

In simulated treatment studies, contrastive left .0159 less bias than reconstruction under gentler adjustment and .0099 less under the usual one. Local alone left .0045 less than contrastive under the gentler adjustment. The order reversed under the usual one. The same 272 people have been used repeatedly, so this is a screening result. [Group results](back/result.json) · [Follow-up](../stage470/NOTES.md)

**External check.** The [separate AMIGO comparison](../stage469/RESULTS.md) also found a small gain from the whole-brain match. On 146 volumes in 1,354 people, it added .0033 [.0017, .0051] over local matching alone. The lead over matched reconstruction was .0444 [.0413, .0474]. Against the stronger, older autoencoder it was .0238. The AMIGO reader was refitted in that population, and its targets differ from ADNI's. These results did not enter the 1 mm decision.
