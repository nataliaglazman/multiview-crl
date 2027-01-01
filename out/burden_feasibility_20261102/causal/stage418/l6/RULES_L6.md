# Stage 418, attempt L's second control: plain patterns as the second task

Written 29 Dec 2026, about 03:05 GMT, after attempt L's seed 42 was read (arm 2, the usual match and "say the scan's 256 loudest local-detail patterns": R2 of the 253 measures .323 against .268, +.055 [.044, .067]; bias .020 less) and before anything of this network. RULES_L.md, points 2 and 9, asks for this control if an arm helps. Within Natalia's 30 GPU hours.

- **The network:** arm 2, seed 42, but the 256 patterns it must say are the loudest PLAIN ones of the scan as shown (voxels as they are, `fly418.Fly` kind plain, `targets_plain.npz`, made and checked with arm 2's targets). All else is arm 2's: start, scans, moves, batches, weight 4, steps, learning rate.
- **Question, ruled:** is it the local detail, or does any task of saying the scan's patterns do it? R2 of the 253 measures, both scans, last step, arm 2 minus this network, attempt L's reader, 1,000 draws of the 272 people. **THE DETAIL MATTERS if .015 or more with the interval above 0. ANY PATTERNS DO IT if this network gains .015 or more over the usual network and arm 2 is less than .015 better. Otherwise CAN'T TELL.** One copy each; copies differ by .003 to .008.
- **Described:** bias, own variation, faint third, lesion load, and this network against the usual one with 128 plain numbers beside it.
- **Stopping:** attempt L's: a loss that is not finite, or the right partner among 32 found less than half the time at step 2,500. At most 110 minutes of a graphics card; about 1.2 hours expected.
- It counts as a control, not as an attempt at a fix.
