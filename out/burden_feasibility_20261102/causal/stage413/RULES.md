# Stage 413: do turned-up scans need a code with more room? Rules

From the brief of the project's assistant (28 Dec 2026, 18:49 GMT), with how I carry it out. Written before any network of this stage was trained, but for six runs of up to 600 steps with seed 99 for the timing, which nobody reads.

**Natalia's approval,** 28 Dec 2026, 18:47:53 GMT, on the card "Try turned-up scans with a wider code on the simulated brains?": "Yes, and ADNI if it passes". The card: "10 networks on the lab PC tonight, about 3 hours. If 3 of 5 hold the spot, 3 networks on ADNI scans with drawn spots, about 3 GPU hours on the cluster, once."

**Why.** On the assistant's small drawn pictures with many things that both pictures share, the faint disc is read only when the picture is turned up AND the code is wide (32 shared things: 11 numbers turned up 0, 128 as drawn .30, 128 turned up .90). Stage 398 used 11 numbers and held the spot in 0 of 5.

## Part 1, simulated brains, lab PC

**Networks.** Stage 398's command word for word, with `--content-units 512` in place of 11: the same 2,000 training people, scans, step ("turned up": stage 398's bank, floor .01), random batches of 32, 20,000 steps, learning rate, random moves, checkpoints every 2,000 steps. Seeds 6 to 10. Five on the turned-up scans, five on the scans as drawn (stage 302's bank). Two at a time, both of a seed together, seed 6 first. The width is only this setting: the last straight map (4,096 to 512) and with it the start weights change, the learning rate and the loss do not.

**Reader, one for every wide code** (`wide413.py`): numbers with a spread of 1e-6 or less left out, the rest standardised, cut at -20 and +20, standardised again; then stage 326's reader (read326.read, one block; kernel ridge, settings by 3 folds inside 5 folds of the 1,000 new people). Own part of each factor, T1 and FLAIR apart, last checkpoint.

**1. Main question.** A network holds the spot if its own part reads R2 .40 or more from T1 and from FLAIR. **PASSES: at least 3 of the 5 turned-up networks.** That opens part 2.

**2. Is it the turning up?** The spot's own part, weaker scan type, turned up minus as drawn, pair by pair. **YES: higher in five of five pairs and by .10 or more on average.** NO: anything else.

**Rival, known before:** the 512 loudest patterns of the scans as drawn with the same reader and people read the spot at **.46 from T1 and .71 from FLAIR, so they hold it.** A pass of the networks is therefore said together with these numbers. So is this: stage 326 trained ten whole-brain codes of 128 numbers (50,000 steps, sulcal width weakened to 40%, spot the same); none held the spot (-.01 to .00).

**Described, no line:** all eight factors; the right partner of 32 and the held-out loss; the spot at every kept checkpoint; the last layer before the code; a reader fitted on the training people.

**Checks; if one fails, nothing is read.**
- Before training, done (check413.json): with this reader the spot stays at -.01 to .01 in all ten 11-number codes of stages 302 and 398, and the other factors come out as before (within .03, brain size up to .11 higher and ventricles up to .03); shuffled people read 0.
- Every run ends in DONE after step 20,000, its loss at least halves from step 50, all numbers are finite, and its settings are stage 398's (stage 302's) but for the width and the name.
- A run that stops is started once more from the beginning.

## Part 2, ADNI, only if part 1 passes

Stage 398's part C: three contrastive networks (stage 364's set-up, seeds 1, 2, 3, real contrast, 512 numbers, 20,000 steps) on the 2 mm scans with the 32 drawn spots, turned up with patterns learned on the 1,121 training people, floor .01. Keeps the spots: .40 or more from T1 and FLAIR in the 431 new people. 3 of 3 "comes back", 2 of 3 "in most runs", else "doesn't". Sent once. It gets rules of its own before anything is sent.

**Settled now, before part 1 is read: what a new person's scan has outside the training people's patterns is left out.** In the formula it would get the largest gain of all. Training people have nothing there, and 1,121 people span far less of a real scan than 2,000 simulated ones (there it was 1.3% of the new people's variation before the step and 10% after), so the network would meet something loud in new people that it never saw. In part 1 stage 398's scans stay as they are.
