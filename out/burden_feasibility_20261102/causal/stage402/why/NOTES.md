# Why local matching reads worse on ADNI (stage 402, follow-up)

Natalia, 28 Dec 2026 20:38 GMT: "Can we try to understand further why this doesn't work". No ADNI training. Rules:
[RULES.md](RULES.md) (20:46 GMT) and [CHOICES.md](CHOICES.md) (21:14 GMT), both before any of these ADNI numbers. Seed 1
read 21:43 GMT, seeds 2 and 42 at 22:49 and 23:28 with the same scripts. **All three give the same answers** (table below).
Numbers in the text are seed 1's.

**In short.** The local task asks for the wrong thing, and it can't be answered. Its exact answers (the contrast of 1 and 2 mm
spots at fixed places) say hardly anything about the 253 brain measures: read directly, R² .03 for small structures against
.20 for the ordinary code, and nothing on top of it. T1 and FLAIR also sit about 1.6 mm apart, so one hardly tells the other's
answers. From about step 6,000 the network therefore learned the training people by heart, and the brain measures got worse.
Lining the scans up triples the agreement of T1 and FLAIR but does not make the answers say more. In a simulation with ADNI's
difficulties, local matching works again once people are lined up with each other, not once T1 and FLAIR are. Figure:
[why.png](why.png).

## The seven reasons

| Reason | On ADNI, seed 1 | In the simulation | Word |
|---|---|---|---|
| 1. T1 and FLAIR hardly agree on the detail | .091 of its variation in new people (1 mm spots .040, 2 mm .143): **hardly**. Because they are out of line: **yes** (below) | T1 and FLAIR out of line alone: gain 0 of .52, **breaks** | **supported** |
| 2. Too much detail for 512 numbers | the best 512 directions hold .153 of new people's answers: **too many** | 40 more small signals, same code: gain .13 of .52, **breaks**, and brain and ventricle size read .19 lower in 6 of 6, **repeats the damage** | **supported** |
| 3. The detail says little about anatomy | the exact answers read .027 / .041 on small / large structures, plain's code .198 / .321: **hardly**. On top of plain's code they give .013 [.010, .016] less than a second plain code | none (judged on ADNI alone) | **supported** |
| 4. Learned by heart | gain over knowing nothing: training people +.676, new people **-.328**, worse than no answer: **mostly by heart** | 1,121 people seen 570 times: gain .08 of .52, breaks, but only because ordinary matching then learns the small signals itself; nothing was learned by heart there (new / training .93) | supported by the rule's wording, on ADNI's evidence alone |
| 5. When does the damage come | **late**: at step 4,000 no gap (+.004), then -.003, -.010, -.024, -.052 at 6,000, 10,000, 14,000, 20,000 | | described |
| 6. Where is it lost | **the network itself reads worse**: the last layer before the 512 numbers already has .76 of the gap | | described |
| 7. Weight | the local task's pull is .5 of the usual one's at the start and **8.5 times** it at step 20,000 | | described |

Expected beforehand and wrong: that the answers would say "some", the damage would come partly from the start, and most of it
would arise in the 512 numbers.

**All three seeds.** Reasons 1 and 2 don't depend on the network, so they are the same for each.

| | seed 1 | seed 2 | seed 42 |
|---|---|---|---|
| small structures, ordinary / local code | .198 / .146 | .207 / .155 | .205 / .153 |
| 3. exact answers beside plain's code, against a second plain code | -.013 [-.016, -.010] | -.006 [-.008, -.004] | -.007 [-.009, -.005] |
| 4. gain of the local task, training / new people | +.676 / -.328 | +.666 / -.322 | +.663 / -.318 |
| 5. local minus ordinary at step 4,000, 10,000, 20,000 | +.004, -.010, -.052 | +.005, -.014, -.052 | +.002, -.007, -.052 |
| 6. share of the gap already in the last layer | .76 | .67 | .60 (word: between) |
| 7. local pull against the usual one, start / end | .5 / 8.5 | .5 / 9.0 | .5 / 9.7 |
| new people's own fine detail held, local / ordinary | .006 / .003 | .006 / .003 | .007 / .003 |
| ordinary code predicted by the local one (by a second ordinary one) | .68 (.92) | .71 (.93) | .71 (.93) |
| T1 and FLAIR units agree in new people, local / ordinary | .46 / .84 | .48 / .84 | .48 / .84 |

**How the reasons fit together.** Reason 3 is why there was nothing to gain on these measures. Reasons 1 and 2 are why the
network could not learn the task in a general way. Reason 4 is why it lost ground instead of standing still.

The simulation adds one thing the ADNI checks can't show: the difficulty that matters most is that people are not lined up with
each other (extra versions below). That may also be behind reason 3, since one fixed place holds different anatomy in different
people. How far ADNI's people are out of line after the rigid move was not measured here.

### Out of line is what kills the agreement, but lining up would not help the measures

| | out of line | lined up |
|---|---:|---:|
| T1 and FLAIR agree, 1 mm scans, people split by their offset (median 3.08 mm; .87 mm) | .017 | .211 |
| T1 and FLAIR agree, 2 mm scans, same people, as stored and aligned by stage 224 | .141 | .440 |
| the exact answers read small / large structures, same 2 mm scans | .039 / .067 | .038 / .065 |

The rule in [ALIGNED.md](ALIGNED.md) (21:21 GMT, before any of its readings): **not worth another training for these measures.**
Combined with plain's code the lined-up answers read small structures .009 [.006, .013] worse than a second plain code; +.010
was needed. The same with 2 and 4 mm spots in 12 mm blocks (agreement .571, reading .047 / .077).

**Larger spots say more.** Same recipe, stored 1 mm scans:

| Spot | T1 and FLAIR agree | read small / large structures |
|---|---:|---:|
| 1 and 2 mm (the task) | .04, .14 | .027 / .041 |
| 3 and 6 mm | .22, .32 | .099 / .139 |
| 12 mm | .35 | .110 / .153 |
| ordinary code, for scale | | .198 / .321 |

**But nothing the ordinary code doesn't already hold.** The rule in [BIGGER.md](BIGGER.md) (21:44 GMT, before the reading at
21:51): **not worth another training** for these measures. Beside plain's code, against a second plain code, small structures:

| Beside plain's code | small structures | their own parts |
|---|---:|---:|
| answers from 3 and 6 mm spots | -0.001 [-0.005, +0.003] | +0.004 [+0.001, +0.007] |
| answers from 12 mm spots | -0.002 [-0.006, +0.002] | +0.005 [+0.002, +0.008] |
| the network's last layer before the 512 numbers, for scale | +0.014 [+0.009, +0.019] | +0.011 [+0.008, +0.013] |

+.010 was needed. Its own earlier layer gives more than any raw answer. That fits stage 415, which matched larger boxes on
learned features and gained (.311 against .266 at 2 mm). It differs from this stage in more than size.

### What the network did instead: it learned the training people by heart

- On training people it beats what the same spot in the other scan can tell by more than two to one (gain .676 against .300).
  That takes recognising the person. On new people the same spot could give .245; the network's answers lose .328. Moving
  the scans changes nothing (+.62, -.33). Even shrunk to the best size, its answers give new people +.013.
- The code holds .006 of new people's fine detail. Ordinary contrastive holds .003, the autoencoder .005, the untrained
  network .008. **The detail never got into the code.**
- What went in instead pushed other content out. In new people the local code predicts .68 of ordinary contrastive's code (a
  second ordinary run: .92), and ordinary contrastive predicts .48 of the local code.
- The T1 and FLAIR codes of new people stop agreeing: mean correlation of a unit .87 at step 2,000, .79 at 6,000, .46 at
  20,000 (ordinary: .87, .86, .84).
- Stopping at step 4,000 would have avoided the harm, but brings nothing either: +.004 [-.002, +.010] on small structures.
- **Nothing hidden was found.** Beside plain's code, the local code adds less than a second plain code does (-.006 small,
  -.014 large), and on the measures' own parts just as much (.000, -.001).

## The simulation where it worked, one difficulty at a time

R² of the weaker scan, mean of six paired runs. Rules as in RULES.md.

| Version | 2 voxels, plain / local | 4 voxels | 6 voxels | brain and ventricle size | gain on new / training people |
|---|---|---|---|---|---|
| base | .07 / .59 | .97 / .98 | .98 / .97 | .61 / .74 | .98 |
| T1 and FLAIR out of line | -.01 / -.01 | .49 / .53 | .68 / .70 | .69 / .68 | .80 |
| people out of line | -.01 / -.01 | .00 / .00 | .01 / .00 | .48 / .50 | .97 |
| random moves | -.01 / -.01 | .10 / .47 | .90 / .97 | .94 / .93 | .98 |
| 1,121 people, 20,000 steps | .84 / .92 | .92 / .96 | .91 / .96 | .36 / .56 | .93 |
| 40 more small signals | .00 / .13 | .95 / .94 | .96 / .95 | .58 / .39 | .97 |
| all five | -.01 / -.01 | .00 / -.01 | **.69 / .33** | .85 / .86 | **.39** |

It worked there because the small signals sat at the same place in everyone, both scans were lined up, and those signals were
what was scored. All five difficulties together repeat what ADNI shows: nothing gained on the small signals, larger ones lost
(six voxels, not foreseen in the rules), and the task partly learned by heart.

### Extra versions, described only

Chosen after seeing the main versions, with their own notes written before each ran ([EXTRA.md](EXTRA.md) to
[EXTRA5.md](EXTRA5.md)). Finished 29 Dec 2026, 01:32 GMT. Table below, from `python extra_table.py`.

- **What decides is whether people are lined up with each other.** With all five difficulties local matching gains nothing.
  Take away only the offsets between people, and it reads four-voxel signals at .76 against ordinary contrastive's .04, in 6 of
  6 runs, and loses nothing else, although T1 and FLAIR stay 1.6 voxels apart. Take away only the offset between T1 and FLAIR,
  and it still gains nothing and still loses six-voxel signals (.86 to .41). With both lined up: .71 to .90. How exact must it
  be? With offsets between people as the only difficulty, up to 1 voxel an axis leaves a gain at four voxels (.17 to .72), up
  to 2 leaves none (1,500 steps).
- **Ordinary contrastive gains from lining up either.** With all five difficulties it reads six-voxel signals at .69. That
  becomes .86 once T1 and FLAIR are lined up (higher in 5 of 6 runs; brain and ventricle size +.03) and .88 once people are.
  Four-voxel signals need both: .71, against .04 with only people lined up and nothing with only T1 and FLAIR.
  **A forecast for stage 422** (ordinary networks on lined-up 1 mm scans; written 29 Dec, 01:36 GMT, before any was trained):
  small features somewhat better, broad anatomy hardly. That is more than I told Natalia on 28 Dec ("I don't expect it to
  change the main results").
- **Random moves in training hide the smallest signals from ordinary contrastive, even with long training.** 20,000 steps, no
  other difficulty: two voxels .93 without moves, nothing with moves of up to 1.5 or 3 voxels; four voxels .95, .96, .68. (After
  1,500 steps moves of 3 left .10 at four voxels, so part of that was slow learning.) Local matching gets some of it back, since
  its answers come from the unmoved scans: .62 at two voxels with moves of 1.5, .92 at four with moves of 3.
- **The moves should stay all the same.** Brain and ventricle size go from .47 without them to .77 and .93. With the other four
  difficulties and no moves, ordinary contrastive learned its training people by heart (one run): its T1 and FLAIR codes agree
  at .97 on them and .32 on new people, and six-voxel signals fall from .82 to .00.
- **The simulation flattered local matching.** Its ordinary code had 12 numbers and 1,500 steps. With 24 numbers ordinary
  contrastive reads the two-voxel signals at .75, with 48 at .89 (local matching .95), and with 12 numbers and 20,000 steps
  at .84 (.92; 1,121 people) or .93 (.92; 2,000 people). So most of stage 401's gain came from a narrow code and short
  training. ADNI's runs have 512 numbers and 20,000 steps.
- **At two voxels small offsets are enough.** T1 and FLAIR .8 voxels apart (median) already take away the whole gain there.
- **Larger patches (3 and 6 voxels) do more harm.** Six-voxel signals fall from .69 to .15 with all five difficulties, and from
  .89 to .28 with T1 and FLAIR lined up (three runs).
- **The harm to brain and ventricle size from 40 more signals isn't a lack of room.** It stays with 24 and 48 numbers (-.36,
  -.23). Weight .25 removes the harm, and the gain with it. Own numbers for each task (12 and 12) avoid most of the harm (.77
  to .74) and keep part of the gain (.14 to .38).

The last queue was cut short on 28 Dec, 23:30 GMT, because the PC is shared, with these results already seen: `fix_moves` and
`fix_pair_moves` stopped after one run (neither method learned the small signals), the 1,500-step versions with larger patches
after one run (uninformative, see EXTRA4.md) and `big_fix_pair` after three. `still_long` was never run: it equals `steps`.

| Version | runs | 2 voxels, plain / local | 4 voxels | 6 voxels | brain and ventricle size | gain, new / training people |
|---|---:|---|---|---|---|---:|
| **How much out of line is too much? (one difficulty alone, 1,500 steps)** | | | | | | |
| nothing out of line | 6 | .07 / .59 | .97 / .98 | .98 / .97 | .61 / .74 | 0.98 |
| T1 and FLAIR out of line by .8 voxels (median) | 6 | -.01 / -.01 | .83 / .85 | .93 / .93 | .82 / .83 | 0.95 |
| by 1.6 voxels | 6 | -.01 / -.01 | .49 / .53 | .68 / .70 | .69 / .68 | 0.80 |
| people out of line by up to 1 voxel an axis | 6 | -.01 / .00 | .17 / .72 | .93 / .75 | .51 / .63 | 0.97 |
| by up to 2 | 6 | .00 / -.01 | .00 / -.01 | .33 / .40 | .44 / .60 | 0.98 |
| by up to 3 | 6 | -.01 / -.01 | .00 / .00 | .01 / .00 | .48 / .50 | 0.97 |
| **Few people, or many steps?** | | | | | | |
| 1,121 people, 1,500 steps | 6 | .17 / .71 | .96 / .97 | .97 / .97 | .61 / .74 | 0.97 |
| 2,000 people, 20,000 steps | 6 | .93 / .92 | .95 / .97 | .95 / .96 | .47 / .58 | 0.95 |
| 1,121 people, 20,000 steps | 6 | .84 / .92 | .92 / .96 | .91 / .96 | .36 / .56 | 0.93 |
| **Is moving in training only slower learning? (20,000 steps)** | | | | | | |
| no moves (the same runs as 2,000 people above) | 6 | .93 / .92 | .95 / .97 | .95 / .96 | .47 / .58 | 0.95 |
| moves up to 1.5 voxels and degrees | 6 | -.01 / .62 | .96 / .96 | .98 / .97 | .77 / .69 | 0.97 |
| up to 3 | 6 | -.01 / -.01 | .68 / .92 | .97 / .97 | .93 / .89 | 0.98 |
| **Is the harm from 40 more signals a lack of room, or the weight?** | | | | | | |
| 12 numbers, weight 4 | 6 | .00 / .13 | .95 / .94 | .96 / .95 | .58 / .39 | 0.97 |
| 24 numbers | 6 | .14 / .58 | .95 / .94 | .96 / .95 | .77 / .40 | 0.96 |
| 48 numbers | 6 | .47 / .86 | .96 / .96 | .96 / .96 | .85 / .62 | 0.97 |
| 12 numbers, weight 1 | 6 | .00 / .10 | .95 / .95 | .96 / .96 | .58 / .48 | 0.97 |
| 12 numbers, weight .25 | 6 | .00 / .01 | .95 / .96 | .96 / .97 | .58 / .62 | 0.97 |
| 12 numbers for each task | 6 | .14 / .38 | .95 / .96 | .96 / .97 | .77 / .74 | 0.97 |
| the same without the extra signals | 6 | .75 / .92 | .97 / .98 | .98 / .98 | .87 / .88 | 0.98 |
| 48 numbers without the extra signals | 6 | .89 / .95 | .97 / .98 | .98 / .98 | .89 / .92 | 0.97 |
| **All five difficulties, some taken away again (20,000 steps)** | | | | | | |
| all five | 6 | -.01 / -.01 | .00 / -.01 | .69 / .33 | .85 / .86 | 0.39 |
| T1 and FLAIR lined up | 6 | -.01 / -.01 | -.01 / -.02 | .86 / .41 | .88 / .88 | 0.50 |
| no moves | 1 | .00 / .00 | -.01 / -.01 | .00 / -.03 | .25 / .07 | -0.46 |
| both | 1 | .00 / .00 | .00 / .00 | .02 / .00 | .24 / .41 | 0.80 |
| people lined up | 6 | -.01 / -.01 | .04 / .76 | .88 / .90 | .86 / .87 | 0.88 |
| T1, FLAIR and people lined up | 6 | -.01 / -.01 | .71 / .90 | .97 / .97 | .92 / .89 | 0.94 |
| **Larger patches (3 and 6 voxels)** | | | | | | |
| all five difficulties | 6 | -.01 / -.01 | .00 / -.01 | .69 / .15 | .85 / .86 | 0.66 |
| T1 and FLAIR lined up | 3 | -.01 / -.01 | -.01 / -.01 | .89 / .28 | .88 / .89 | 0.87 |
| no difficulty | 1 | .01 / -.02 | .96 / .82 | .97 / .98 | .59 / .77 | 0.99 |
| all three position errors | 1 | -.01 / .00 | -.01 / -.01 | .01 / -.01 | .77 / .78 | 1.05 |
| the same with 1 and 2 voxels | 1 | -.01 / .00 | -.01 / .00 | .01 / .00 | .77 / .77 | 0.85 |

## Checks

- Gates, all pass: the recomputed answers equal the saved ones (largest difference 4e-06, every place alike), my codes the
  exported ones (3e-04 and 2e-07 of their size), the held-out loss the training log's at every step (4e-05), and plain's
  code read again gives stage 371's saved reading (1.2e-07).
- The same gates pass for seeds 2 and 42.
- [recount_read.py](recount_read.py): 832 numbers of the readings from the per-measure scores, largest difference 5e-06.
- [recount_why.py](recount_why.py), agreement of T1 and FLAIR again from the scans with numpy alone (22:00 GMT): 1 mm, best and worst
  lined-up thirds, 2 mm stored and aligned, largest difference 6e-06 ([compare_recount.py](compare_recount.py)).
- The simulation's base gives stage 401's result (.59 against .58).

## Cost

One graphics card for 39 minutes over three jobs (`burden-why402-s1`, `-s2`, `-s42`: 14.0, 12.7 and 12.3) and six short
processor jobs. The simulation ran on the PC.

## What this cannot show

- Which change would make local matching help on ADNI. That needs training.
- That the detail is worthless for everything. The 253 measures are sizes and thicknesses. For something that sits at a fixed
  place, like the drawn spots of stages 355 and 418, local answers may say much more.
- "The exact answers" are read with the study's reader from 982 people; a stronger reader might find
  more in them.
- The simulated scans are small and their extra signals are spots. Only the T1-FLAIR offsets and the moves are matched to ADNI.
- Whether the anatomy is gone from the code or only harder to read out of it. With local matching the code spreads new people
  over twice as many directions (99 against 51), which makes any reader's work harder. The last layer reads worse too.
