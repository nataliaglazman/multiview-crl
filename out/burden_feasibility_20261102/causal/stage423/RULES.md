# Stage 423: does lining up T1 and FLAIR raise the readings at 2 mm? (Rules, 29 Dec 2026; frozen before any training: frozen_at.txt, frozen.sha256)

**Asked:** Natalia, 29 Dec 2026 06:13:34 GMT, chose "Yes, add the 2 mm test" on the card "Also run a quick 2 mm test of the lined-up scans?": "Three contrastive networks on the lined-up 2 mm scans you already have, against your three saved ones: about 2 GPU hours." The project's assistant set the limit, 3 GPU hours with crashed starts, and asked for a new set in place of the existing one (06:13 GMT), and will tell Natalia. Not covered: training the saved networks again, other kinds, more seeds.

**No result of stage 422's 1 mm networks was seen before these rules were frozen** (only training losses; none of the three is finished or read).

## The scan set, `adni/bank_n4_96_aligned` (new folder; nothing overwritten)

The existing lined-up 2 mm set (`bank_n4_96_coreg`, stage 227) has 1,541 of the 1,552 people and FLAIRs resampled twice (.85 of the sharpness at 1 mm). Each would be a second difference. So a new set is built from stage 422's corrected FLAIRs (`ADNI_flair_on_t1_once_cut`: one resampling, the same voxels at 0 as before) with exactly the steps of `bank_n4_96`: N4 in the mask at 1 mm, means of 2 x 2 x 2 voxels, the 96 box, z-scored, float16. T1, people and order are links to `bank_n4_96`. The 11 people who can't be lined up keep their current row; 2 have the December FLAIR. Stage 422's builder, unchanged, with other names (`build423.py`).

**All of these, or nothing is trained:** the old rows of 24 people come back exactly; T1, people and order equal; everything finite; at most 5% with the December FLAIR and only the 11 known people with their current one; FLAIR sharpness new/old, median, within .97 to 1.03; T1-FLAIR agreement on 2 mm spots in new people (stage 402's functions, one 2 mm voxel a spot) at least 1.5 times the current set's. The offset is a property of the FLAIR files, and these are the files of stage 422's set: deep grey 1.33 mm before, .028 after, nobody at 2 mm or more. If a gate fails, or the build takes over 2 hours: stop and ask; no fallback to another set. No change to the set after the agreement is seen.

**Outcome (29 Dec 06:37 GMT): all hold.** 24 of 24 old rows come back; T1, people and order equal; one step 1,539, December FLAIR 2, unchanged 11, the 272 scored all in one step; sharpness .999 (.990 to 1.008; the December version .927); agreement in new people .140 on the current set and .430 on this one (3.1 times); 21 minutes. Checksums, first 12 characters: FLAIR train cbdeb7c1ea2a, val 66b4e64976a1, test e7f09cc5a59d; T1 train d78cc6d744c8, val fab3b2e8f9b2, test 423c77ce9812; people train 75fa26fdff79, val 2c84afdfa704, test 110f6930ec07.

## The networks

Stage 333's 2 mm whole-brain contrastive network, seeds 42, 1, 2: its programs (`stage333/whole333.py` 6d8974e37ec5, `stage301/warm.py` 74919e5963e4), every setting (moves of up to 1.5 voxels = 3 mm, up to 3 degrees, 512 numbers a scan, batches of 32 look-alike people, 20,000 steps). **Only the scan set differs.** Read at step 20,000.

The random moves stay as they were, separate for T1 and FLAIR. In training they put two lined-up scans of a person 5.0 mm apart on average over the brain, against 5.6 mm with the current offsets (stage 422). **Lining up takes away only about a tenth of the distance in training,** so these moves may hide most of what it could give. The same move for both scans is another test and is not run.

## The question

Does the code from the lined-up scans read more than its same-seed partner's? 253 FreeSurfer measures, four kinds of measure counting alike, both scans side by side, the paper's reader (stage 406's program), 710 people to fit, the 272 new people to score. D = lined up minus current, mean of the three pairs. Interval: 1,000 draws of the 272 people and of the three pairs (stage 406's).

**Line: .014.** One copy's luck is .0086 (standard deviation of six 1 mm networks, stage 406). The three 2 mm partners spread by less (.268, .265, .265), but three copies measure a spread poorly, so the larger value is used. The mean of three differences then has a standard deviation of .0070; the line is twice that.

- **RAISES:** D at .014 or more and the interval above 0.
- **LOWERS:** the mirror.
- **CAN'T TELL:** anything else. A real gain under .014 most likely ends here.

**Described only, no word:** each pair; each scan alone; the 12 medial temporal measures' own parts; bias left, one test with both scans; small against large structures (stage 402's groups, `sizes422.json`; the forecast is a little help for small features, hardly any for broad ones); cross-reading (saved network on the lined-up scans, new network on the current ones; T1 codes don't change with the set); learning curves.

**Expected, written now:** no difference that can be told; D between 0 and +.01.

## Gates (one fails: that network is not read, and there is no answer from fewer than three)

- **P:** each job first trains stage 333's network of its seed on the CURRENT set for 500 steps: losses within .005 or 2% of the saved run's, held-out loss before training within .002. Only then does it train on the new set.
- **T:** every argument equal to the partner's but for the scan set and the output folder; 11 evaluations; all finite; the training loss at step 20,000 at most half that at step 50.
- **R:** the same people in the same order; stage 415's readings of the three partners come out again within 1e-4; a second program that shares no code gives the same answer.

## Graphics card time

Stage 333 took 42 to 45 minutes a network on a V100, its 500-step repeat included. Three: about 2.3 hours. Each job stops at 3,500 s over all its starts, so all together stay under 3 hours. Jobs go on from their last save (every 1,000 steps) and wait while a job of another of the project's sessions waits for a card.
