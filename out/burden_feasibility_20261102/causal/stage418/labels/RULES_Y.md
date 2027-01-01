# Stage 418, yardstick 3: the same encoders trained WITH labels (described only)

Written 29 Dec 2026, about 01:40 GMT, before it was run. A yardstick for what a network of this kind can say about the 253 measures; not a method, not a candidate fix, its labels go nowhere else. It uses card time, so it counts in the 30 hours.

- **Network and scans:** the two encoders of the usual recipe (stage 333: 512 numbers a scan, seed 42's start), the same scans, the same separate moves (1.5 voxels, 3 degrees), 32 people a step, the recipe's learning rate and optimiser. No match. One straight line from both standardised codes (1,024 numbers) says the 253 measures; mean squared error, each measure at mean 0 and spread 1 over the people it is trained on; missing values left out.
- **People:** the 710 measured training people less 140 kept out (drawn at random, seed 418). Batches at random.
- **Steps:** 10,000, saved every 1,250. The step that counts has the lowest error on the 140, unmoved scans. The 272 new people are not looked at in training.
- **Read on the 272 new people:** (1) the network's own predictions, both scans; (2) the shared reader on its codes: whole, own variation, faint third, lesion load, both biases; (3) the same reader fitted only on people the network has not seen (the 140 and the 272, five folds, scored on the 272), and the usual contrastive code and local detail read the same way, because the reader's 570 other people are the ones this network has learned by heart.
- **Cannot be concluded:** 570 labelled people are few; a larger set or another network could do better. It is a lower mark for what labels give, not a ceiling.
- Cost: about .3 to .5 GPU hours; stopped for good at 45 minutes.
