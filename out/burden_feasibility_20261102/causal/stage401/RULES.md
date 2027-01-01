# 401 · Does matching local differences through the final code help small features?

28 Dec 2026, before training or scoring. Local simulation only. Earlier local matching trained an intermediate map. Here the added task can use only the final vector. Expect a lead over the autoencoder on the smallest features. Less sure it will add to ordinary matching because broad anatomy may still dominate.

## Test

Use the central 24³ crop of the study's fixed-position paired simulated T1 and FLAIR volumes, unchanged splits of 2,000 training, 400 validation and 1,000 test people. Use one scan at a time for each encoder. Add six independent signals per subject. Each is a soft sphere of diameter 2, 4 or 6 voxels, two per size. The same strength distribution at each size, uniform with mean zero and standard deviation .20 in scan units, opposite signs across scans. Centres at offsets (±7, −6, −6), (±7, 6, −6), (±7, 0, 7) from the crop centre, with independent uniform motion up to .4 voxel per axis per person, shared by the two views. Rotate sizes over the three pairs of sites. Use each arrangement twice, six paired runs (seeds 4010–4015), fresh signals and starts per run. The same background people recur. A controlled test of local contrast at different sizes, with aligned views. No conclusions about varying locations across the brain, natural structures or patients.

## Training

All three methods see the same scans, batches and initial encoders. Two separate networks, one per scan type, same initial weights. Three 3D convolutions (4, 8, 16 channels, kernel 4, stride 2, padding 1, GELU), flatten, linear map to 12 numbers. No augmentations. AdamW at .001, clip gradient norm at 2, 1,500 steps with 32 distinct random subjects per batch. Score the final step only and show the common untrained start. No signal labels or site coordinates go to the training code.

- Autoencoder rebuilds its own scan through a mirrored decoder with mean squared error.
- Plain contrastive matches the paired codes by cosine after standardizing each unit over the batch, temperature .1, sum both directions.
- New method adds a training-only task, weight 4. Compute mean intensity differences against the surrounding neighbourhood at 1 and 2 voxel scales. Remove linear dependence on the first four principal components of a coarse (3³) scan using only training people, then standardize. Within each 6³ block and scale keep the location with the strongest absolute correlation between views. Randomly sample eight locations per scale per step with probability proportional to the squared correlation. Separate linear heads use only the standardized final code to predict the other scan's differences. Per location, match the correct person among that person and the seven closest batch alternatives in coarse anatomy, with negative squared prediction error as the score. Average cross entropy over people and locations, sum both directions. Discard heads at inference.

## Reading and decision

Fit the same readers from the frozen 12 numbers per scan on training people. Choose linear or quadratic ridge and penalty (.0001, .001, .01, .1, 1 times sample count) per target by validation error. R² is one minus test squared error divided by the test sum of squared deviations from its mean. Average the two independent signals of each size, then take the weaker scan per run. Also report the individual scans and the brain and ventricle factors as checks. No choosing a seed, location or checkpoint.

Gates before a claim: same starts and batches, finite losses decreasing from first 100 to last 100 steps, mean test R² ≥ .40 per size in each scan for a linear ridge reader on raw local 6³ cubes with known locations, mean R² ≤ .02 in every method and size with test labels shuffled. The raw reader is a visibility check only.

- Evidence of an advantage over the autoencoder on 2-voxel features requires a mean lead of at least .05 in the weaker-scan score, positive in at least five of six paired runs and positive on average for each scan.
- Credit the added task only if it also clears the same rule against plain contrastive and loses no more than .03 on average at **each** larger size versus plain. Call the advantage preferential to small features only if the new lead over the autoencoder at 2 exceeds that at 6 by .05 or more.
- Otherwise report exactly which comparisons fall short. Show paired run differences and a descriptive uncertainty interval by resampling runs. Six runs on the same backgrounds cannot establish generality. No tuning on these results.
