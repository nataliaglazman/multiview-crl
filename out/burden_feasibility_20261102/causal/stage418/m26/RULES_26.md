# Stage 418, attempt 26 ("M"): does the second task keep the dimmed spot in simulated brains, and whose detail should the code say?

Written 29 Dec 2026, about 04:30 GMT, before any network of it was trained, from the coordinator's rules (relays of 03:53 and 04:02 GMT). **Nothing is trained for it before Natalia's own yes:** the yes of 28 Dec names networks on the ADNI scans, these are simulated brains.

**Networks.** Stage 413's as-drawn arm word for word (stage 302's simulated brains with the spot at 40% strength, 2,000 training people, 512 numbers, random batches of 32, moves of 2 voxels and 3 degrees, 20,000 steps), seeds 6, 7, 8, with a second task: L2's, unchanged. One straight layer a scan type must say, from the code, the 256 loudest local-detail patterns (seven maps, filters of the same size in voxels) of a scan exactly as a network was shown it; mean squared error, weight 4 a scan type; patterns, averages and spreads from the 2,000 training people's unmoved scans.
- **M-own:** each code says its OWN scan's patterns. **M-other:** the T1 code says the FLAIR scan's, the FLAIR code the T1 scan's.
- As drawn, no second task: stage 413's seeds 6 and 7; seed 8 is trained here first.
- The trainer is stage 415's copy of stage 267's, used on ADNI in L2; the scans are held on the card. Its differences are options that are off. Check: at step 0 the trainer's own readings of the 400 people outside training equal those of the as-drawn run of the same seed within .005.
- Order: seed 8 as drawn; seed 6 of both versions; then seeds 7 and 8. **If a version's seed 6 reads the spot's own part below .20 from both scans, its other two seeds are not trained, and that is said.** Up to 7 networks. Card time is counted in the 30 hours, wherever they run.

**Reader:** stage 413's (wide413.py), five folds in the 1,000 new people, last checkpoint, T1 and FLAIR apart.

**Rules, for each version**
1. **HOLDS THE SPOT** if its own part reads R2 .40 or more from T1 and from FLAIR in 3 of 3 seeds; in 2 of 3: "in part"; else: does not.
2. **NO HARM** if no other factor's own part falls by more than .05 against the as-drawn network of the same seed, mean over seeds and scans. Any that does is named.
3. **THE THEORY'S PREDICTION HOLDS** if the scan's own style (its three made-up contrast factors: brightness gain, offset, noise; each scan type draws its own) is read at least .05 worse from M-other than from M-own, mean over the factors, scans and seeds, with the same sign in every seed.

**Described:** the as-drawn networks on every line; the second task's 512 numbers themselves without a network; the spot at every kept step, also the as-drawn networks' at step 2,000, where they still had .19 and .25; the right partner of 32 among new people; the second task's error on 400 people outside training at steps 1,000, 2,000, 4,000 and the last; the bias left when the spot is the missing confounder, penalties chosen as in attempt N, beside nothing adjusted and the complete code; the paper's simulated graph test, if it runs unchanged.

**Known before:** as drawn, 512 numbers: spot .00/.04 (seed 6) and .00/.24 (seed 7) from T1/FLAIR; turned-up scans .12/.50 (seed 7; seed 6 fails too). The second task's 256 local patterns read the spot's own part .540/.752 without a network, no other factor below .507.

**Limits.** All networks see the same 2,000 people and are read on the same 1,000: seeds differ in start, batches and moves only. The spot is one small round lesion at a fixed place. The simulated scans' style is simple (gain, offset, noise), and gain and offset are drawn within limits, so their outer values cannot be told apart.
