# Stage 422 part B: does lining up T1 and FLAIR at 1 mm raise the readings? (Rules, 29 Dec 2026; frozen before any training: frozen_at.txt, frozen.sha256)

**Asked:** Natalia, 28 Dec 2026 21:50:10 GMT: "Can we also run the correction at the same time thoughv". The project's assistant reads this as one network of each kind, seed 42, and set the limit: 26 GPU hours, crashed starts, checks and cross-reading included (28 Dec 22:25 GMT). Not covered: more seeds, other settings, the same random move for both scans, a second try after a result.

## The one change

Three networks are trained again, each exactly as its saved partner of seed 42, on `bank_n4_192_aligned` in place of `bank_n4_192`. T1 is the same in every voxel; each FLAIR sits on its own T1 (part A, NOTES.md).

| kind | trainer | partner on the current scans |
|---|---|---|
| usual contrastive | stage 276's (7722db0a2a5e) with three lines more, a save every 1,000 steps: 4c5d9edbb40a | stage 276, seed 42, step 20,000 |
| autoencoder | stage 313's (dce3bcec9fd4) with the same three lines: a79da6de575f | stage 313, seed 42, step 20,000 |
| contrastive with 256 small matches | stage 421's as frozen 28 Dec 22:36 GMT: job_train421.sh 19baf2c045f2, whole421.py f14a84369798, warm.py 24518f19c93e, with its tag for another scan set; used only once its thread has tested it | stage 421, seed 42, step 20,000 |

The same 1,552 people in the same order, 1,121 of them in training; seed, start, batches of 32 look-alike people, 512 numbers a scan, 20,000 steps. Only step 20,000 is read.

**Random moves stay as they were.** `jitter` in the trainers moves each scan of each person by its own draw: up to 3 voxels (3 mm) along each axis and 3 degrees about each axis. So two perfectly lined-up scans of one person are 5.0 mm apart in training, on average over the brain (4.0 mm from the shifts alone, the rest from the turns). With the current offsets it is 5.6 mm. (600 people's own offsets with random draws of both moves; brain points turned about the box's middle.) **In training, then, lining up takes away about a tenth of the distance.**

**People without a correction.** 11 keep their current FLAIR: 9 in training, 1 in validation, 1 in the test split. None is among the 272 new people that are scored; 4 are among the 710 people the reader is fitted on, on both sides alike.

## The question

For each kind: does its code from the lined-up scans read more than its seed-42 partner's? Reading: 253 FreeSurfer measures, four kinds of measure counting alike, both scans side by side, the paper's reader (stage 406's program), 710 people to fit and the 272 new people to score. D = lined up minus current. Interval: 1,000 draws of the 272 people.

**One copy each, so training luck decides how small a difference can be believed.** Saved copies at step 20,000 (six seeds) spread by .0086 (usual contrastive: .259 to .279) and .0045 (autoencoder: .244 to .256), standard deviation. Two single runs then differ by luck alone with a standard deviation of .012 and .006. For the small matches the three seeds of stage 421 are used, but never less than .0086, because three copies measure a spread poorly.

**The main test is the average of the three kinds**; the single kinds are secondary, because four chances to pass are too many for one claim.

**Main: all three together,** the mean of the three D. RAISES at .0122 or more with its interval over people above 0; LOWERS mirrored; otherwise CAN'T TELL. The line is twice the luck of that mean (.0061) and grows with the small matches' spread by the same formula. If the small matches can't be trained within the hours, or fail a gate, the main test is the mean of the other two, with a line of .014; this is decided before any code is read.

**Secondary, per kind.** Line = twice the luck of a difference: **.024** usual contrastive, **.013** autoencoder, **.024 or more** small matches.
- **RAISES:** D at or above the line, and the interval over people above 0.
- **LOWERS:** the mirror.
- **CAN'T TELL:** anything else. This is the likely word for a real gain smaller than .02. It does not mean that lining up doesn't help.

The spread of the saved seeds stands beside every difference in the report.

**If sharpness differs.** Part A compares the FLAIRs' sharpness (NOTES.md). They differ clearly if the median person's new/old ratio lies outside .97 to 1.03. Then every gain or loss is reported as "from lining up or from sharpness, not told apart". Inside, sharpness is said to be alike.

## Described only, no word

**Cross-reading,** for each kind: the saved seed-42 network read on the new FLAIRs, and the new network read on the current FLAIRs. Trained on current or lined-up, read on current or lined-up: four readings, so that what training on lined-up scans adds is seen apart from what reading them adds. T1 codes don't change with the set that is read, by construction.

**Small and large structures** (asked by the assistant, 29 Dec 2026 01:37 GMT, before any training): the difference for the 127 small and the 126 large ones, in stage 402's groups (at or below the median volume of their kind of measure; `sizes422.json`), the four kinds counting alike. The forecast, from stage 402's simulation (`stage402/why/NOTES.md`): lining up helps small features a little and broad measures hardly at all.

Each scan alone; own variation (192 measures, and the 12 medial temporal ones); bias left, one scan and both; lesion load; hippocampus; the four kinds of measure; contrastive's lead over the autoencoder on lined-up scans; learning curves; people matched right among 32.

## Expected, written now

- Usual contrastive and autoencoder: no difference that can be told. Stage 227 found that lining up moved what 2 mm boxes say about deep grey and temporal measures by no more than .005, the autoencoder never compares the two scans, and the training moves hide much of the offset.
- Small matches: a gain is likeliest here (+.00 to +.02), probably under the line. Its boxes are about 21 mm wide, so 1.5 mm matters little for most people.

## Limits, written before any result

- **The random moves may hide most of what lining up could give:** they put the scans 5.0 mm apart on average, with the current offsets 5.6 mm. Giving both scans the same move is another test and is not run.
- One copy of each kind; the same 272 much-used people.
- The new FLAIRs are placed with one linear resampling, as the current ones were, but at another position between the voxels. Part A reports the sharpness.
- Four fifths of 1% of the training people stay out of line.

## Gates (one fails: that network is not read)

- **S, the set:** part A's gates and checks pass; checksums, first 12 characters: FLAIR train ad4d3e2712e6, val d5bc7111c42d, test 46da7168cbe6; T1 train e3d44388a0fc, val 0f0741a940ac, test 1a347af6f2ee (links to `bank_n4_192`); people train 75fa26fdff79, val 2c84afdfa704, test 110f6930ec07.
- **T, settings:** the trainer's checksum; every argument equal to the partner's but for the scan set and the output folder; 11 evaluations; everything finite.
- **P, usual and autoencoder:** the repeat on the current scans, under Order below. **Small matches:** with weight 0 and the small matches computed all the same, the first 500 steps give the losses of this stage's own usual contrastive run on the lined-up scans, within .005 or 2%, and the same held-out loss before training within .002. So the usual run goes first.
- **L:** the loss each run trains on is at step 20,000 at most half its value at step 50.
- **R:** the same people in the same order; stage 406's readings of the partners' codes come out again within 1e-4; a second program that shares no code gives the same answer.

## The set must be good first (all of these, or nothing is submitted)

T1 equal to `bank_n4_192` in every voxel, people and order unchanged; at most 5% with the twice-resampled December FLAIR and only the 11 known people with their current one; offset left good by NOTES.md (deep-grey median under .1 mm, at most 1% at 2 mm or more); agreement of T1 and FLAIR on 2 mm spots in new people at least 1.5 times the current set's.

**Outcome (29 Dec 01:38 GMT): all hold.** T1, people and order equal; 2 people with the December FLAIR, 11 unchanged; offset over the brain 1.54 mm before and .034 after (deep grey 1.33 and .028), nobody at 2 mm or more; FLAIR sharpness new/old .999; agreement on 2 mm spots in new people .091 on the current set and .352 on this one (3.9 times).

**The set was built twice.** The first set passed the placement gates and the offset check, but its FLAIRs came out sharper than the current ones: ratio 1.095, outside .97 to 1.03. The cause: BET, run on each FLAIR by itself, had set 7% (median) of the voxels inside the later SynthStrip mask to 0, and the original FLAIR has real values there. With those zeros gone the spread inside the mask was 9% smaller, and scaling by it raised every contrast by 9%: a second change beside the lining up. In the second set these voxels are 0 again, moved together with the scan by stage 224's transform, not left at their old places (`cut422.py`). Nothing else changed. This was decided on sharpness and spread, before the T1-FLAIR agreement of either set was read for it and before any training. No further change to the set, unless a check fails; then the assistant is asked.

**The placement test, said plainly.** Its first limit was a correlation of .9999 with the stored FLAIR. After 4 of 48 people missed it (.99983 to .99989) it was relaxed to .999. The misses are what rounding to whole numbers gives (NOTES.md), and gate S, the place itself, was not touched. It is not relaxed again.

## Graphics card time

| | seconds a step | hours |
|---|---|---|
| usual contrastive, 20,000 steps | 1.12 (three saved runs) | 6.2 (they took 6.1 to 6.2, evaluations included) |
| autoencoder, 20,000 steps | 2.02 (three saved runs) | 11.3 (11.2 to 11.4) |
| small matches, 20,000 steps | its thread estimates | about 7 |
| first steps repeated on the current scans (500 usual, 200 autoencoder), gate P of the small matches | | about 0.5 |
| cross-reading and codes, inside each training job | | about 0.4 |
| **sum** | | **about 25.4 of 26** |

Caps, counted over all starts of a job: usual 7.0 h, autoencoder 12.0 h, the cross-reading of a kind counts in its own cap; the small matches get what is left of 26 h when the usual run has ended, and are not started if their measured speed doesn't fit. Every job goes on from its last save (every 1,000 steps). The three lines that save change no number: on made-up scans, killed after a save and continued, both kinds end with exactly the weights of an unbroken run of the unchanged trainer.

**Order.** Usual contrastive and autoencoder at once. Each first repeats its saved partner's first steps on the CURRENT scans (losses within .005 or 2%, held-out loss before training within .002) and only then trains on the lined-up set. The small matches after the usual run. Nothing is sent while a job of stages 402 to 405, 420 or 421 waits for a card.
