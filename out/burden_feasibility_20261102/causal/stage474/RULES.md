# Stage 474: can the T1 and FLAIR codes agree better without losing anatomy? (saved 2 mm networks, nothing trained)

Natalia, 30 Dec 2026, 15:07:16 GMT, in the project chat: "is there anything else we can do with this information to improve the contrastive? i want the codes to be well aligned". The project's assistant added: first what needs no training; judge agreement and reading together, "because a code can align perfectly by dropping anatomy"; a new training is NOT approved.
Written before any code of this stage was made. The method was tried only on made-up codes (`sim/`). The time of freezing is in `frozen_at.txt`. Lab PC only, no cluster job.

**Known before writing.** Agreement as quoted for the paper (T1's code guesses FLAIR's, line fitted on 710 training people): usual .676, small + big .540, small only .463, autoencoder .516. With 64 directions of equal weight inside the 272: .547, .443, .339, .302. Reading of the 253 measures, both scans: usual .266, small + big .321, small only .320, small matches answered by the other scan + big .311, own fine detail .323 (seed 42), other scan's fine detail .293, shared part of it .319, autoencoder .247, with small matches .298.

## What is measured, for every network and every changed code

People: the 982 of the paper's reader. 710 were in the networks' training, 272 were not. Only the 272 are scored. Five folds (the reader's).
- **AGREEMENT:** the share (R2) of one scan's code that a straight line (ridge) guesses from the other scan's code. All 512 numbers scaled alike, both ways averaged. The line is fitted on the new people of the other four folds (about 218), so nothing learned by heart helps or hurts. Beside it the same for the 64 strongest directions, each made equally large.
- **READING:** R2 of the 253 FreeSurfer measures, four kinds counting alike, both scans' codes side by side, the paper's reader. Also T1 alone and FLAIR alone.
- **SWAP (described):** a reader fitted on one scan type's codes, used on the other's.
- Intervals: 1,000 resamples of the 272 people, copies drawn again too.

## Part 1. The networks that exist

Three copies each: usual contrastive (333); small + big, answered by the own scan (420); **small + big, answered by the OTHER scan (415)**; usual match + own fine detail (418 L2); small only, and autoencoder + small matches (462); ordinary (344) and tuned autoencoder (353); tuned contrastive (404); untrained. One copy: usual match + the other scan's fine detail, or the shared part of the own (418, attempts 24 and 25).
**Rule for 415 against 420:** BETTER ALIGNED if agreement is at least .03 higher, interval above 0, three of three. NO COST THAT COUNTS if its reading is less than .010 lower and the interval lies above -.015; COSTS READING if at least .015 lower with the interval below 0; else CAN'T TELL. All others are described.

## Part 2. Changing a finished code, without labels

**The step ("there and back").** One straight line guesses FLAIR's code from T1's, one the other way. Both are fitted on the 710 training people, but the ridge penalty of each is the one that guesses the NEW people of the four other folds best. A training person's two codes agree partly because the network learned that person by heart; the new people then ask for a larger penalty. T1's code is sent to FLAIR's and back. What comes back is what both scans share: each direction is multiplied by its squared agreement. Fewer or more trips (.1 to 4) change the code less or more. No measure is used anywhere.
**Main path: trips.** On made-up codes it kept much more of the reading at the same agreement than cutting directions off. **Other ways of changing the same code:**
- `loud`: the same shrinking, but with the scan's own code in place of the other scan's. It favours strong directions and never sees the pairing. This is the main control.
- `agree`: keep only the 256, 128, 64, 32 or 16 directions that agree best (what the assistant proposed); `strong`: keep as many of the strongest; `random`: keep as many random ones.
- `naive`: one trip with the penalties chosen on training people, to see whether learning by heart misleads.

**Questions, for `big` (420), main, and for `cross` (415, only trips and loud), each with its own words.** The target is the usual network's agreement (mean of its three copies). Along each path the reading at the target is found by a straight line between neighbouring points, in every resample.
- **Q1. AS WELL ALIGNED AS THE USUAL NETWORK AND STILL READS MORE:** YES if at the target the main path reads at least .015 more than the usual network, interval above 0, three of three. NO if the difference is under .015 with the interval's top under .03, or the path never gets there. Else CAN'T TELL.
- **Q2. WHAT IT COSTS:** the same point against the untouched code. NO COST THAT COUNTS: less than .010 lower and interval above -.015. COSTS READING: at least .015 lower, interval below 0. Else CAN'T TELL.
- **Q3. IS IT THE PAIRING?** Main path minus `loud` at the target: YES if at least .010 higher, interval above 0. NO DIFFERENCE if the interval lies within .010. Else CAN'T TELL. If `loud` never gets there: YES, SAID SO.

**Described:** one trip for every network, also those without a big match (can the step stand in for the match?); for the cut at 128, 64 and 32 directions, the reading of the rest, and of both parts beside each other (dropping against sorting); reading by kind of measure; how well each pair of directions agrees in new people and in training people; swap after the step; every point of every path.

## Gates (if one fails, nothing is read until it is explained)

Stage 471's six kinds: both old agreement numbers and the reading come out as saved, within .002. The other networks read as on the cluster within .005: 415 .311, 418 L2 seed 42 .323, attempt 24 .293, attempt 25 .319.

## Plain explanations, named before the results

1. **Strong directions agree best anyway** (brain size, ventricles). Any shrinking that favours them raises agreement. `loud` and `strong` show how much of the gain is only that.
2. **The measures are FreeSurfer's, made from T1.** What only T1 shows of the anatomy counts as reading and lowers agreement. So a cost is expected, and it is not a fault of the step.
3. The step only turns directions down; a reader could turn some of them up again. Only the cut (`agree`) takes them away for good.
4. The same 272 people have judged many stages.

**Expected (mine):** `big` reaches the usual agreement at a reading near .30: Q1 YES, Q2 COSTS READING or CAN'T TELL, Q3 YES. 415 agrees better than 420 by .03 to .06. One trip leaves `small` better aligned than `big` is untouched.

**Not tested here:** bias left in a study, AMIGO, 1 mm, curves instead of straight lines. If the numbers suggest a training, it is proposed to Natalia with its GPU hours, not started.
