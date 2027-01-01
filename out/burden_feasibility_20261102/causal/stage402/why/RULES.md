# Stage 402, follow-up: why does local matching read worse on ADNI?

Natalia, 28 Dec 2026 20:38 GMT: "Can we try to understand further why this doesn't work". No ADNI training. ADNI checks
use the saved networks of seed 1 on the cluster and return group results only. The simulation runs on the lab PC.

## Seen before these rules (so not evidence for them)

- Seed 1 reads worse than plain: -.052 on small, -.097 on large structures (NOTES.md).
- Training records, all three seeds: with local matching, the T1-FLAIR matching loss on the 275 validation people falls
  to about .15 by step 4,000 to 6,000 and then rises (seed 1: .78 at step 20,000), while plain's stays at .03. The
  T1-FLAIR correlation of the code's units in those people falls from .87 to .47 (plain .87 to .84). On training people
  the matching loss stays at .08 (plain .005).
- Stage 224: in the unaligned scans, which the 1 mm bank uses, T1 and FLAIR are a median 1.6 mm apart over the brain,
  38% at least 2 mm. The task compares spots of 1 and 2 mm. People are lined up by a rigid move only.

## Words

- **Place:** one of the chosen 1 or 2 mm patches. **Answer:** a person's standardized local value there in one scan, as
  the training computed it. Averages over places use the training's own sampling weights.
- **New people:** the 431 validation and test people. Compared with random sets of 431 training people.

## Possible reasons, and the check on ADNI for each

1. **The two scans hardly agree on the answers.** Squared correlation between T1's and FLAIR's answers over new people.
   Under .10 hardly, .25 or more clearly, between weakly.
   **Because they are out of line?** (a) the same within the third of all people best and worst lined up (stage 224's
   offsets; places re-chosen on neither group); (b) at 2 mm, the stored against the aligned bank, same people. Matters if
   the better-aligned value is at least 1.25 times the other and .02 higher.
2. **Too many answers for 512 numbers.** Share of the answers' variation in new people that the best 512 directions
   (found on training people) hold. One third or less: too many. Two thirds or more: they fit.
3. **The answers say little about anatomy.** The 253 measures read from the answers themselves (own scan, study reader).
   On small structures: at least plain's code (.198) = they carry it; half or less = they hardly do; between = some.
   Also whether they add to plain's code more than a second plain code does (by .01, interval above 0).
4. **The network learned the answers by heart.** The local loss gained over a prediction that knows nothing, with the
   trained heads: gain on new people / gain on training people. Under one third: mostly by heart. Two thirds or more:
   mostly general. Also, the share of new people's own answers that each code holds (ridge within new people).
5. **When does the damage come?** The gap to plain on small structures at step 4,000 as a share of the gap at 20,000. Two
   thirds or more: from the start. One third or less: late.
6. **Where is it lost?** The same gap read from the last layer before the 512 numbers, as a share of the codes' gap. One
   third or less: squeezed out of the 512 numbers. Two thirds or more: the network itself reads worse.
7. **Weight.** Described: the size of the local task's gradient against the usual one's at step 20,000.

Gates: the recomputed answers equal the saved ones (largest difference .01, or places chosen alike in 99%); my codes equal
the exported ones (relative difference under .001); plain's code read again gives the saved reading (.001).

One training seed. The checks are repeated on seeds 2 and 42 when they finish.

## The simulation where it worked (stage 401), made harder one step at a time

Same scans, planted signals, networks, reader and six paired runs. Plain against local matching. The changes:

- **base:** none (should reproduce stage 401: .577 against .072 at two voxels).
- **moves:** in training each scan is moved separately by up to 3 voxels and 3 degrees, the answers stay those of the
  unmoved scans (as on ADNI).
- **pair:** T1 and FLAIR out of line by a fixed offset per person (median 1.6 voxels, 90th percentile 4.5), all people.
- **people:** each person's scans displaced by up to 3 voxels per axis, both scans alike.
- **passes:** 1,121 training people and 20,000 steps, so each person is seen about 570 times (stage 401: 24).
- **crowded:** 40 more two-voxel signals at other places, shared by both scans, not scored; the code keeps 12 numbers.
- **all:** all five together.

Measured as in stage 401 (weaker scan, 1,000 new people): two-voxel signals, and brain and ventricle size (broad anatomy).
Beside them the ADNI checks 1 and 4, and the T1-FLAIR correlation of the codes in new people.

- **Breaks the gain:** the lead at two voxels falls to one third of base's or less. **Dents it:** up to two thirds.
- **Repeats the damage:** broad anatomy reads lower than plain by .05 or more on average, in at least 5 of 6 runs.

## How the answer is put together

A reason is **supported** if its ADNI check is positive and the simulation shows it can break the gain or repeat the damage;
**possible** if only one of the two; **not supported** if neither. Reason 3 has no simulated version and is judged on ADNI
alone. Several can hold at once. This cannot show which change would make local matching work on ADNI: that needs training.

## What I expect

1 hardly to weakly, and alignment matters. 2 too many. 3 some. 4 mostly by heart. 5 partly from the start, growing. 6 mostly
in the 512 numbers. In the simulation, pair, people and passes break or dent the gain; passes repeats the damage.
