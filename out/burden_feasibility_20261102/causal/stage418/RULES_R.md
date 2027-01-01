# Stage 418: random filters in place of edges and blobs (described only)

Written 29 Dec 2026, about 02:10 GMT, before any of it was made. Asked for by the project's coordinator (relay of 01:46 GMT), who saw on made-up brains that twelve random filters do nearly as well as attempt J's hand-made maps as long as their sign is dropped. Processor only, no network, no rule: nothing here can count as a win.

- **As in RULES_LOCAL.md:** scans (`bank_n4_96`), people, folds, reader, bias, lesion load, averages over 2.5 voxels at every second voxel, equal spread over the training people with the same floor and cut, the loudest patterns learned on the 1,121 training people.
- **Changed:** the six detail maps give way to 12 maps from random 3 x 3 x 3 filters (normal numbers, mean taken out, length 1; the same for T1 and FLAIR): 4 on the scan, 4 with spacing 2 after a blur of .7 voxels, 4 with spacing 3 after a blur of 1.4 voxels. The absolute value is averaged. The coarse map stays: 13 maps.
- **Rows:** two draws of the filters (seeds 1 and 2); 512 numbers alone, 128 alone and 128 beside each of the three contrastive codes; seed 1 once more with the sign kept.
- **Shown beside:** the contrastive codes alone, with 128 local-detail numbers and with 128 plain ones, local detail alone, small matches; whole measures, own variation of all and of the faint third, both biases.
