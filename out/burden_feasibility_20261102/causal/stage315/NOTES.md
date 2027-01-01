### Stage 315: at 1 mm, with only the loss changed, does the contrastive model's lead grow as the code narrows? (training; claimed 22 Dec 13:33, rules written 22 Dec 13:34, before any of its code, runs or results; desktop session 0cb0e764)

The user (22 Dec): "let's also train the matching autoencoders at 256, 128 and 64 if they don't exist". They do not exist. The
only other 1 mm autoencoders (stage 157's 20 units, stage 180's 64 units) have another input, network and training.

- **Why.**
  - Stage 313 trains the contrastive model at 512, 256, 128 and 64 units, but the matching autoencoder at 512 only. So at
    the narrow widths it cannot say what the loss does.
  - Stage 314 (2 mm): read well, the best contrastive code reads the brain better than the best autoencoder, at every width.
    Its notes say that this does not show that the loss is the reason: those models differ in more than the loss. In the one
    2 mm pair in which only the loss differs (E512 and P512, both at step 20,000) the autoencoder leads, .276 against .251.
- **Known before these rules:** every result in HANDOFF and the stage notes by 22 Dec 13:30. In particular:
  - R1's own reads (stage 314, average over the 192 measures): .302 side by side, .324 averaged.
  - 2 mm, other set-ups (stage 312): from 512 to 64 units the autoencoder loses .022 on average and the contrastive code
    .003; the contrastive code loses .108 of lesion load. At 64 units it still leads on lesion load, by .103 [.013, .175].
  - Of stage 313's twelve runs, only losses at up to step 3,500 have been seen. Nothing has been read from their codes.

#### Runs (nine; seeds 42, 1 and 2; one GPU each)

**P256, P128, P64:** stage 313's P1 job (R1's job, trained to rebuild the unmoved scan) with a narrower code. Together with
stage 313 this makes two losses by four widths, three seeds each. **Within a width only the loss differs; within a loss only
the width.**

- Each is read at its own stopping point (stage 267's rule on its held-out rebuild loss), and a second time at the step at
  which its contrastive twin (same width, same seed) stops.

#### Rules (new people; "C" is the contrastive model, "A" the autoencoder, both at one width)

1. **Own fine detail, at 256, 128 and 64 units.** Stage 313's split with the fair cut, its rule 1 and its gate P, unchanged:
   for C against A, and for A against C. f and L come from the same simulation at each width, before the scoring job.
2. **Which loss reads the brain better, at each of the four widths?** C minus A. The mean over the 192 FreeSurfer measures,
   each measure's R² the middle of three runs (stage 314's average). Both scans, each loss read the way stage 314 found best
   for it: C's averaged code, A's T1 and FLAIR codes side by side.
   - At least +.01, interval above 0: **contrastive ahead**. At most −.01, interval below 0: **autoencoder ahead**. Otherwise
     **about even**.
   - Second measure: lesion load, with ±.05 in place of ±.01 (stage 312's margin).
3. **Does the loss matter more in a narrow code?** Rule 2's difference at 64 units minus the same difference at 512 units.
   - At least +.01, interval above 0: **the contrastive lead grows**. At most −.01, interval below 0: **it shrinks**. Otherwise
     **no clear change**. Lesion load: ±.05.

- If A read at its twin's step gives another word for a rule: **depends on the step**.
- The people are the same at every width, so four widths are not four tests. A lead is called steady only if it is clear at
  every width (stage 312's rule).

| Outcome of rule 2 | What it would mean for the paper |
|---|---|
| contrastive ahead at every width | On real scans, the loss by itself makes the code read the brain better. If rule 3 says "grows": the more so, the narrower the code. |
| about even, or different words at different widths | The paper does not credit the loss for stage 314's lead. The rest of the set-up made it. |
| autoencoder ahead | The paper says so. |

No result here says anything about treatment effects or about data other than ADNI's.

#### Described, no rule

- Does a narrower autoencoder keep P1's own fine detail (stage 313's rule 4, for the other loss)?
- Every way of reading (T1, FLAIR, side by side, averaged) for every model; memorising; held-out losses by width.

#### Gates

- **C:** the trainer is stage 313's copy, unchanged. A trial on made-up scans at 64 units must finish, continue after a stop to
  the same weights, and export the right width at both steps. The submit script compares each job's flags with the first line of its
  contrastive twin's own log: only the loss and the memory option may differ.
- **T, trained:** stage 313's gate for P1 at every width: the training loss at step 20,000 is at most half its value at step 50,
  and the held-out loss at the stop is at most .364. A width with an untrained run is not read.
- **N:** the simulation at each width: a planted .05 is found in at least 80% of draws at every noise level.
- **I, S:** as in stage 313 (same people in the same order at the steps named; no subject ID in anything copied back).
- **Checks:** the job must repeat stage 314's reads of R1 (.302 and .324) within .002.
- Stage 313 is scored first, by its own rules. If one of its gates fails, that is solved before this stage is read.

#### Other explanations, named before the results

1. **A weaker autoencoder.** It sees moved scans and must rebuild unmoved ones. Gate T guards against a failure only.
2. **The way of reading.** Stage 314 chose it on the same new people, for other models. All ways are shown for both.
3. **The step.** The losses stop at different steps. The second reading covers this.
4. **Memorising.** Every rule is read on new people.

#### Expectation (before any result; low confidence)

- Rule 1: C's own part is a trace or a small yes at each width. A's own part is below .01. "Cannot tell" at one width or more, 35%.
- Rule 2, 512 units: contrastive ahead 55%, about even 35%. 64 units: contrastive ahead 60%, about even 30%. Lesion load: no clear
  difference at most widths.
- Rule 3: no clear change 50%, grows 40%, shrinks 10%.

#### Submitted (22 Dec, 13:37; written 13:46, before any result)

- **Trial of the job on made-up scans (gate C), at 64 and 256 units:** passes. A run stopped at step 4 and continued ends with the same
  weights as an uninterrupted one; the code has the right width; the exports are at the run's own stop and at its twin's.
- **Flags:** each command equals the first log line of its contrastive twin, plus `--recon-only --one-scan-type-at-a-time`.
- **Running:** all nine on V100 32 GB cards, the twins' kind, since 13:38. About 2.0 s per step, so done about 01:15 on 23 Dec.
- **A side effect of the submission.** To make room, the scheduler moved two of stage 313's running jobs at 13:37:54. Nothing was lost for good.
  - Stage 313's R256 seed 42 and R128 seed 1 went on from their step-2,000 checkpoint: about 1,700 steps, half an hour, done again.
  - Stage 305's scoring job (`burden-s305-score2`, session db0ddce2) started again from its beginning at 13:37:32, probably for the same reason. But it
    started again at 13:54:58 too, when nothing of mine was submitted, and its log shows no error either time. So the cause is not certain (corrected 13:57).

#### The simulation (gate N; `sim315.py`, 216 full-size draws; written before any result)

Stage 313's made-up worlds, with the pair's codes narrowed (the 2 mm codes keep 512 units).

- 256 units: f = 0.0004, L = 0.0200. A planted .05 reads .035 to .040, found in every draw. Gate N passes.
- 128 units: f = 0.0064, L = 0.0200. A planted .05 reads .034 to .041, found in every draw. Gate N passes.
- 64 units: f = 0.0153, L = 0.0200. A planted .05 reads .031 to .042, found in every draw. Gate N passes.

**The narrower the code, the blunter the test.** With nothing planted, "only" reads .0004 on average at 512 or 256 units in the noisiest codes,
and .0105 at 64 units. So:

- "Only" is not compared across widths. Each width has its own f, fixed here.
- At 64 units gate P often sees nothing fainter than a full copy. The most that can be said there is then "holds it more faintly, or drops it". In
  two of twelve draws it missed the full copy as well, which reads "cannot tell".
- A "no" means nothing as large as about .05.

#### The scorer (`score/score315.py`; written after the submission, before any result)

- Stage 313's loader, split, gate P and reader, unchanged; this stage's file only names the arms and holds rules 2 and 3. Six unit tests pass.
- Rule 2 takes each measure's middle run, then the average (stage 314's way). Stage 313 averages first and then takes the middle run; the
  two differ by little, and only this stage's way is used here.
- **The whole scoring job was tried on the PC** (`score/trial_score.sh`; 440 made-up people): every part, the join and the check for subject IDs
  pass, and the rules' text reads as meant. The trial's first try stopped on my made-up loss reports, whose layout was wrong; the scorer was right.
- The averaged reading here (stage 313's reader) and stage 314's use the same folds, grid, standardizing and resamples (compared line by line), so
  the check against stage 314 (.302 and .324) should pass to rounding.

#### Running (written 22 Dec 13:55)

- `wait_s315.sh` watches from the PC since 13:50 (`wait.log`, `wait.pid`). When the nine runs are done and stage 313 is read, it submits **one**
  CPU scoring job, copies back the group results and writes `score/rules.txt`. If Run:ai's login has expired by then, it says so and keeps trying.
  Only the user can renew it. A scoring job that the scheduler moves is waited for again.
- Expected: runs done about 01:15 on 23 Dec; stage 313 read about 01:00; this stage read about 02:00.

**The cluster may take places back (written 22 Dec 14:04, before any result).** The project's share is 1 GPU; it holds 22. Any run can be moved at any time, and
a moved run goes back to its last checkpoint (2,000 steps: about 67 minutes for an autoencoder, 38 for a contrastive run). So every time given here may slip.

- Seen so far: stage 305's CPU scoring job was started four times in 41 minutes (13:16, 13:37, 13:54, 13:58) and never got to finish. The second start
  fits this stage's submission; the fourth fits stage 316's twelve GPU runs (session a2ff1eda), of which eleven wait; the third fits nothing I know.
  Its own session is writing a version that can continue.
- So the scoring job may now be started again by the cluster: a finished part is marked and not done again; a real failure still stops for good.
  Only `job_score.sh` and `submit_score.sh` changed; no score code, rule or threshold did. Tested part by part (finished, failed, killed); the dry run passes.

---

#### Result (scoring job `burden-s315-score`, submitted 23 Dec 01:11, read 01:19; recorded 23 Dec by session 0cb0e764; `score/rules.txt`, `score/score.json`)

All gates pass at every width, and stage 314's two reads of R1 come out again exactly.

**Rule 2, the 192 measures: contrastive ahead at every width.** R² on 272 new people, each loss read its best way:

| units | contrastive | autoencoder | lead | lead, autoencoder read at its twin's step |
|---|---|---|---|---|
| 512 | .324 | .262 | +.063 [+.049, +.076] | +.039 [+.027, +.049] |
| 256 | .320 | .270 | +.051 [+.037, +.065] | +.032 [+.020, +.040] |
| 128 | .310 | .266 | +.044 [+.032, +.057] | +.023 [+.013, +.032] |
| 64 | .288 | .254 | +.034 [+.021, +.047] | +.020 [+.008, +.030] |

- **So, as the rules say: on real scans, the loss by itself makes the code read the brain better.** This holds for ADNI at 1 mm. It says nothing about
  treatment effects.
- Looked at afterwards: at every width, and at both steps, each of the three contrastive runs reads more than each of the three autoencoder runs. The
  contrastive code is ahead in every way of reading (T1, FLAIR, side by side, averaged), always with the interval above 0.

**Rule 3: the lead shrinks as the code narrows,** −.028 [−.037, −.018] from 512 to 64 units (twin's step −.019 [−.029, −.008]). The contrastive code
loses .036 on the way, the autoencoder .008.

**Rule 2, lesion load: no steady lead.** Ahead at 512 (+.212) and 256 units (+.172), about even at 64. At 128 the word depends on the step.

- Do not lean on 512 and 256 either. Runs of one model differ a lot (R256: .59, .38, .67; R1: .63, .38, .64), and the interval covers the people, not the runs.

**Rule 1, own fine detail: cannot tell** for the contrastive code at every width and for the autoencoder at 256 units; "no" for the autoencoder at 128 and 64.
Gate P fails wherever it is needed. Stage 313's result says why.

**Is this autoencoder just weak (explanation 1)?** Not by what it reads, though it does rebuild worse.

- P64 reads .254 (.269 at its twin's step). Stage 180's 64-unit 1 mm autoencoder, trained its own way, reads .266.
- P1 reads .262 (.285). The best 2 mm autoencoder reads .283 (stage 314).
- Its held-out rebuild loss is higher (.345 to .357 against stage 180's .307 to .316). Probably that is because it sees moved scans and must rebuild them unmoved.

**Why stage 251's 2 mm pair (E512, P512) read the other way (.251 against .276, stage 314).** Three things differ between the pairs, so this does not show
that the finer scans are the reason:

1. **The step.** Both were read at step 20,000. E512's held-out loss is lowest at 2,000 to 6,000 steps. Stopping in time is worth about +.010 (stage 267, K).
2. **A second input.** Both saw the scan and also the scan minus the training average. Without the second one the contrastive model reads +.049 [+.036, +.062]
   more (stage 267, R; each scan read by itself). What it does to the autoencoder is not known.
3. **The scans:** 2 mm against 1 mm.

A 2 mm pair with today's set-up (R_stop's job, trained to rebuild) would separate them. It does not exist, and it needs the user's word.

**Against my expectation.** Rule 2 came out as the likelier word at 512 and 64 units (55% and 60%). Rule 3 did not: "it shrinks" had 10%.
