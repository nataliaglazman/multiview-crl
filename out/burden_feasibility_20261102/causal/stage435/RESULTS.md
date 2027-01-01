# Stage 435. Matching in groups of four

Mean of seeds 42, 1 and 2 on the same 272 held-out people. Each code has 512 values per scan. The first four columns give R² for own variation after removing five common patterns. The 253 column gives R² on the full measures. Higher R² is better. The final two columns give remaining bias under two adjustments in the simulations. Lower bias is better.

## Both scans

| Model | Faint | Middle | Strong | All 192 | Full 253 | Usual bias | Gentler bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| Autoencoder + fine detail | 0.0958 | 0.1222 | 0.2433 | 0.1538 | 0.3103 | 0.4708 | 0.3683 |
| Contrastive + fine detail | 0.1014 | 0.1266 | 0.2517 | 0.1599 | 0.3205 | 0.4619 | 0.3696 |
| Contrastive + fine detail + random fours | 0.1006 | 0.1263 | 0.2505 | 0.1591 | 0.3205 | 0.4621 | 0.3696 |
| Contrastive + fine detail + matched fours | 0.1009 | 0.1263 | 0.2505 | 0.1592 | 0.3201 | 0.4621 | 0.3694 |

## Matched fours minus each comparison

Paired 95% intervals use 1,000 draws of people and training seeds. The last column compares the lead on faint measures with the lead on strong measures.

| Comparison | Faint R² | Strong R² | Usual bias | Difference in leads |
|---|---|---|---|---|
| Contrastive + fine detail + random fours | +0.0002 [-0.0012, +0.0017] | +0.0000 [-0.0023, +0.0024] | +0.0001 [-0.0008, +0.0011] | +0.0002 [-0.0019, +0.0028] |
| Contrastive + fine detail | -0.0006 [-0.0020, +0.0010] | -0.0012 [-0.0029, +0.0005] | +0.0003 [-0.0007, +0.0013] | +0.0006 [-0.0011, +0.0024] |
| Autoencoder + fine detail | +0.0050 [+0.0005, +0.0092] | +0.0072 [+0.0013, +0.0134] | -0.0086 [-0.0116, -0.0056] | -0.0022 [-0.0097, +0.0049] |

## Faint measures

| Model | Both, seed 42 | Both, seed 1 | Both, seed 2 | T1 alone, mean | FLAIR alone, mean |
|---|---:|---:|---:|---:|---:|
| Autoencoder + fine detail | 0.0948 | 0.0965 | 0.0962 | 0.0870 | 0.0659 |
| Contrastive + fine detail | 0.1016 | 0.1019 | 0.1008 | 0.0946 | 0.0775 |
| Contrastive + fine detail + random fours | 0.1002 | 0.1015 | 0.1002 | 0.0951 | 0.0767 |
| Contrastive + fine detail + matched fours | 0.1009 | 0.1022 | 0.0994 | 0.0945 | 0.0771 |

The grouping check compares the variance of ten shared scan patterns within fours with their variance within the batch of 32. The ratio averaged 0.583 for matched fours and 1.000 for random fours.

See [the rules](NOTES.md) and [the full aggregate results](summary.json).
