# Stage 454: the joined code once more

**READ 29 Dec 2026, 21:15 GMT, all checks pass. 1: LEAVES LESS bias, .018 [.015, .022] gentler, .017 [.014, .019] usual. 2: NOTHING LEFT TO GAIN, +.004 [.002, .006]. 3: PARCELS ADD, +.013 [.006, .018], but seeds 1 and 2 give +.007 and +.006.** Natalia's yes 20:27:52 GMT (card: "Yes, one more check"). One job without a GPU, sent 20:43, 32 minutes. Rules: RULES.md. No training is approved.

- Files: `read454.py` (through stage 453's program and stage 384's reader and bias), `job454.sh`, `go454.sh`, `inputs.sha256` (113 saved files on the cluster); rehearsal `trial454.sh`, `world454.py`, logs `trial_first.log` (world "same"; gate 4 at 1e-9 failed by rounding in world "apart") and `trial.log` (world "apart" and four provoked faults, after gate 4 became 1e-6). On real codes gate 4 read 4e-16.

P16: 16 parcels; W: whole brain with small matches; U: usual whole brain. Step 20,000, both scans, 272 people, mean of seeds 42, 1, 2.

| bias left (nothing adjusted .633) | gentler | usual | halved of 245 | R2, seed 42 |
|---|---|---|---|---|
| P16 | .376 | .460 | 54 | .319 |
| W | .376 | .450 | 39 | .332 |
| P16+U | .376 | .458 | 59 | .329 |
| two copies of W | .370 | .446 | 49 | .339, .341 |
| **P16+W** | **.358** | **.443** | **66** | **.352** |

- **1.** Against two copies of W (as many numbers): .012 [.008, .016] gentler, only .003 [.001, .005] usual. T1 alone, P16 less P16+W: .023, .019.
- **2.** Four parcels, one copy of S. Beside W1 and W2 +.005, +.004. Stage 453's +.018 without W mostly goes. Thickness +.011, lesion load +.013. All 16 parcels not tested.
- **3.** Only seed 42 clears the line of .010: say "a little more than a second copy". Seed 42 by kind: ventricles +.033, hippocampus +.030, volumes inside the brain +.016, thickness -.015.
- **For a split code later:** plain 64-number networks of g03, g05, g09, g10 are there (stage 403, seed 42, step 20,000), so four new networks would do, about 6.3 GPU hours (stage 426's S). With W beside the parcels there is little left to gain.
