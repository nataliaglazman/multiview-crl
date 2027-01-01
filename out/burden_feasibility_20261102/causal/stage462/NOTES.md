# Stage 462 – Does the whole-brain match still help?

Natalia approved the two 2 mm controls on the cluster and a conditional 1 mm run, 30 Dec 2026. [Plan](../stage461/NEXT.md). Written before any new training. I expect the lead to narrow and miss .015. The old autoencoder already came within .0134 on the main question. A second look could help it keep more anatomy.

## Controls

Use the three saved stage 420 contrastive networks with independently moved local answers (C). Train three matched autoencoders (A) and three networks with only local matching (L). Use ADNI, the same people and the same 2 mm encoder, V100, 512 numbers per scan, seeds 42, 1, 2, 20,000 steps, batches of 32, neighbourhoods rebuilt every 500 steps, 1.5 voxel shifts and 3 degree rotations. Each code answers the same 256 questions on an independent second movement of its own scan through the same trainable early layers. No target-specific training or readout. Keep the movement streams and start identical. The codes determine the neighbours, so later batches can differ.

- C has whole-brain T1–FLAIR matching plus four times the local loss.
- A reconstructs the clean scan. At each of C's ten saved steps measure the size of the local gradient at the code divided by that of the global match, with the factor four included, on 20 training batches. Use the geometric mean within each checkpoint. Use the first ratio up to step 2,000, then interpolate in log space. Match it with stage 420's weight correction at step 1 and every 50 steps. Save the actual ratios. Recheck the losses against C's logs with stage 420's tolerance (absolute log difference of mean losses at most .3).
- L trains on four times the local loss alone. The global match is logged only. Keep the joint neighbourhood rule, so this removes the whole-brain loss but does not remove all use of paired data.

Check identical starts, finite losses, code shapes, identifiers, steps, the settings against the original trainers and the held-out local accuracy. Compare the early-layer and code gradients separately. Use the same final step for everyone. No selection on validation or test scores. Technical interruptions may resume. No tuning after results.

## Decision before seeing either control

Use stage 447's reader with both scans side by side. The main score is R² on the 253 own parts, the residuals after removing five common patterns. Four anatomical families count equally. Use the same 982 people for the reader, the same 272 unseen by the encoders for scoring and the same 1,000 paired resamples of people and seeds. Reproduce stage 418's gate and the saved stage 447 contrastive scores before reading any new difference. Recount from group draws independently. No individual data leave the cluster.

**Proceed to 1 mm only if** mean C minus A is at least .015, the lower 95% bound is positive, all three seed differences are positive and mean C exceeds mean L on the same primary score. Use unrounded numbers. Report the interval and seeds against L as well. A small or uncertain positive difference against L warrants a follow-up only, not a claim. The saved C must reproduce its absolute result. Failed checks mean no decision until repaired. Whole measures, faintest 64, each family, each scan alone and bias are separate descriptions and cannot change the decision. The familiar split gives a screening result.

On a pass, repeat the three-way comparison at 1 mm with the 1 mm encoder and the same physical movements. Neither the old cross-scan 1 mm contrastive model nor the old same-movement autoencoder supplies the required control. On a miss stop after 2 mm. Only group summaries return to this PC.
