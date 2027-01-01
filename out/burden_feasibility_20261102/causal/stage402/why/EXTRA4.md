# Larger patches (28 Dec 2026, 21:27 GMT, written before these versions ran; described only)

On ADNI everything that puts the two scans, or two people, out of place is 1 to 3 mm: T1 and FLAIR (median 1.6 mm), the
random moves in training (up to 3 mm) and people lined up by rigid moves only. The local task compares spots of 1 and 2 mm.
One explanation would cover all three: **the detail is smaller than the errors in its position.** Then larger patches should
do better under the same errors.

Test, in the simulation of sim402.py: patches of 3 and 6 voxels in the same 6-voxel blocks (`big_`) against 1 and 2 voxels
(`small_`), for the position errors one at a time and together (`errors`: pair, people and moves), with crowding, and with
all five difficulties. Same six runs. Plain contrastive is trained again in each version and must equal its earlier runs.

Expected if the explanation holds: under position errors the larger patches gain on four- or six-voxel signals or on broad
anatomy where the small ones gain nothing. If they gain nothing either, position errors are not the whole story.

Beside it, from the real scans: stage 415 (another session, read 21:25 GMT) matched 256 boxes of about 18 mm on a learned
layer at 2 mm and passed. That test differs in more than the size, so it cannot show that size is the reason.

21:30 GMT, order changed after one run each of `small_errors`, `big_errors` and `big_base`: with 1,500 steps and position
errors neither method learns any planted signal, plain contrastive included (six voxels .01), so those versions cannot show
what patch size does. With 20,000 steps plain reads six-voxel signals at .69 under all five difficulties. `big_all`
therefore goes first and is the comparison that counts (against `all`: plain .69, local matching .33).
