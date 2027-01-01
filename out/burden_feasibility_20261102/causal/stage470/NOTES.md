# Stage 470 – independent second movements at 1 mm

Natalia requested the two controls and a 1 mm repeat if the contrastive model retained an edge. [Stage 462](../stage462/NOTES.md) passed. Both the cluster and the local recount gave PROCEED_1MM. The previous own-part differences were +.0222 against reconstruction and +.0039 against local matching alone. I expect a small lead over reconstruction and a near tie with local matching at 1 mm.

## Before training

Keep the same people and seeds (42, 1, 2), 512 numbers per scan, 32 people per batch, 31 neighbours, rebuild every 500 steps and train for 20,000 steps. Assess the final step, no selection. Use the five-convolution whole-brain encoder on the 192-cube 1 mm bank. Keep the same 256 regions at the 8 mm layer. Move each scan separately by up to 3 voxels and 3 degrees for the code, and again independently for the local answer. Use the same second draws in all three arms, keyed to seed, step, scan type and batch position so a restart preserves them. Recompute early-layer activations during backpropagation to save memory. One shared code and reader for all measures.

- C matches T1 and FLAIR globally, plus four times the within-scan local task.
- L applies four times the local task alone. The usual global loss stays in the logs. Neighbours still use both scans.
- A reconstructs the original scan and applies the same local task. Follow the 2 mm log-interpolated schedule measured on 20 training batches at each of C's ten saved checkpoints per seed. Check mean losses against the training logs within .3 on a log scale. Use the 1 mm trainer's sequential updates for memory. Its first step is reconstruction alone. After step 1 and every 50 steps use both scan types' gradients at the code to update the local weight for the next step. Report the balance obtained.

The cluster runs C then A for each seed, with L independent of their progress. Check matching starts, finite losses, expected exports, subject order, old reference scores and a shuffled control. Resume technical interruptions without retuning. Keep individual data on the cluster. Stage 464's unmoved targets and stage 421's cross-scan targets cannot substitute for C.

## Reading

Use stage 462's reader and rule unchanged. Both scans, same 982 people, score the same 272 held out, primary R² on the 253 own parts after removing five common patterns. The four families count equally. Resample people and seeds together 1,000 times. Require C minus A of at least .015, lower 95% bound above zero and all seeds positive, plus C above L on average. Recount independently. Report whole measures, faintest 64, each scan, each family, simulated adjustment bias and local accuracy separately. No further training follows from this result. The split is familiar, and beating L by a small amount still means most of the performance may come from the local task.
