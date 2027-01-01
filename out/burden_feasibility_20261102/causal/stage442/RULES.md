# Stage 442: can the saved 2 mm networks be taught to forget scanner and movement?

Natalia, 29 Dec 2026, 17:17:37 GMT, on the card "Teach our saved networks to forget scanner and movement, starting tonight?": **"Train them a third longer"**. The option read: "Saved 2 mm networks of both kinds learn with made-up movement and
scanner looks, plus contrastive within one scanner. At most 12 GPU hours on the cluster, answer about 31 Dec." Covered: the runs below, at most 12 GPU hours in all, repeats included; the export of their codes and weights; the usual reading
job on ADNI; scoring on the public scans with stage 439's saved networks. Not covered: other arms, more seeds, tuning, new networks from the start, commits, pushes, anything about individual ADNI people. The plan is the project's assistant's; the
program, the job and this file are mine.

## Rules (written before the first job is sent and before any network, old or new, has seen a public scan)

Frozen 29 Dec 2026, 18:01 GMT.

### The runs: CF, AF, CS and AP, three copies each

Each goes on from a saved network of the same seed (42, 1, 2), with a fresh optimiser (none was saved; the recipe has no warm-up, so it starts at the original learning rate) and with new random draws. Everything not named here is as in the
network's first training: 1,121 training people, batches, learning rate, shifts up to 1.5 voxels, turns up to 3 degrees.

| arm | goes on from | added | steps | limit |
|---|---|---|---|---|
| **CF** | stage 404's tuned contrastive (set-up D) | movement and look | 6,700 | 1 h 30 |
| **AF** | stage 353's tuned autoencoder (set-up C) | movement and look; it draws the scan before them; the two-versions penalty | 13,300 | 1 h 50 |
| **AP** | stage 353's tuned autoencoder | exactly AF without the penalty | 13,300 | 1 h 50 |
| **CS** | stage 404's tuned contrastive | every batch from one scanner group; no disturbance | 6,700 | 40 min |

CF 42 and AF 42 go first. Once their speed is known, the total of all twelve is worked out from it: under 11.5 GPU hours, the rest is sent in the order CF, AF, AP, CS; if not, CF and AF go and the project's assistant decides about the others. The hours
used by all runs together never pass 12: before each send, the hours used and the measured time of what is still running are added up. A run that reaches its limit, or fails, is not sent again. The code read is the one at the last step.

- **Movement** (`move442.py`; numbers frozen 17:16 GMT): half of the scans stay still. The others get strength s = uniform(0, 1) x ramp and, half and half, NODS (3 to 10 short excursions over 1 to 5% of the lines, never the centre line, to two
  positions: a turn mostly about the left-right axis of 5 degrees x 1.7 x s x b x uniform(.6, 1.4), a shift of 3 mm x 1.7 x s x b x uniform(.6, 1.4), b = .7 + .5 |normal|) or JUMPS (1 to 3 lasting changes; turns normal(3) x 5 degrees x s / 3,
  shifts normal(3) x 3 mm x s / 3; the position at the centre line is the true one). Lines run front-back (.6), foot-head (.2) or left-right (.2).
- **Look** (`disturb442.py`): stage 266's four kinds at its strong setting, for every scan: brightness curve .5, uneven brightness .2, blur up to 1 voxel, noise .1 (stage 266's own larger shifts and turns are not taken over).
- Both are drawn separately for a person's T1 and FLAIR, after the ramp 0 to 1 over the first 40% of the steps. T1 and FLAIR of one person share nothing but the person.
- **The two-versions penalty** (AF): W x P, P the sum over T1 and FLAIR of (mean squared difference of the codes of two separately disturbed versions) / (variance of the codes over the people of the batch, averaged over units), beside the rebuilding
  loss summed over T1 and FLAIR. W = .7 x L0, L0 the saved autoencoder's own rebuilding loss, summed over T1 and FLAIR, on the first 320 training people undisturbed; each seed its own, written into its log, fixed after that. (The project's assistant
  set this at 17:28 GMT from made-up networks: a loss of .14 there and a weight of .1.) The trainer's loss is stage 120's: squared error weighted 1.1 inside the brain and .1 outside; it and P enter as means over the two scans, which scales both alike.
- **Scanner groups** (CS), from the T1 header, 1,121 people: Prisma Fit 317, Skyra 156, Prisma 150, MR750 80, Trio 71, Ingenia 68, other Siemens 74, other GE 105, other Philips 100. An anchor person is drawn as before; the 63 look-alikes are the
  nearest of the same group. One person's header lacks the field strength; their model is known, so they are with their model.

### Gates: a run that fails one is not read

The job's own files have their checksums; settings differ from the saved run's only as in the table; the loss on new people at step 0 is the saved network's at its end (within .005, relative where it is above 1); DONE; every evaluation finite; the
code's people are the scans' and none is in two sets; no log holds a subject ID.

### Scoring

Fake difference F, readers, people and intervals are stage 439's (`causal/stage439/RULES.md`): ridge readers for the 253 FreeSurfer measures, fitted on the 710 ADNI training people from the network's own codes; F from the change of the reading in the
same person. T1 code alone for movement (148 people, strong against still), T1 and FLAIR side by side between scanners (20 people). One F a copy; the mean of three copies against the mean of three. Intervals here are **98.75%** (four questions).
"ADNI reading" is the mean R² over the 253 measures in the 272 ADNI test people, with the scans that the question uses.

1. **"A contrastive code can be told to forget movement"** if F of CF is at most .67 of F of the same networks before (stage 404's), the interval of the difference excludes 0, all three copies agree, and CF's ADNI reading is at most .02 lower.
2. **"... to forget the scanner"**: the same between scanners, with both scans.
3. **"It forgets movement better than an autoencoder given the same help"** if F of CF is at most .75 of F of AF, the interval excludes 0, all three pairs agree, and CF's ADNI reading is not lower than AF's.
4. The same between scanners.

If fewer than three copies of an arm pass the gates, its questions are not answered.

Described only: AP against CF and against AF, with the same intervals; CS; AF against the autoencoder before; slight movement; the 8 mm layer; the change in predicted age; how many of the 253 measures are wrongly called different between 74 people lying still and 74 others moving a lot (200 random
draws, both kinds of network).

### Added before the first job

AP was added by the project's assistant at 17:39 GMT, 29 Dec 2026: in made-up networks the autoencoder with the penalty nearly caught up with contrastive, and the penalty is itself a small matching term. Its guesses, changed after those made-up runs:
question 1 65%, question 2 45%, 3 25%, 4 25%; CS a ratio of .9 or more between scanners.

### Known limits

The added steps are few (a third) and only one strength is tried, so "no" means "not with this much". The arms differ from the saved networks also in having trained longer. AF gets one thing CF does not (the penalty), because CF's own loss already pulls
two disturbed scans of a person together. The made-up movement was shaped by eye on two of the 148 movement people (000103 and 000149); they stay in, and F without them is given beside.
