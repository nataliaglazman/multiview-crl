# Stage 323: two ways to turn what the regional code holds into less bias

**The stage in short (four parts, 22 and 23 Dec 2026):**
1. Adjust gently (treatment and outcome read with the outcome's settings and a tenth of the penalties): it cuts the bias left, most with the regional code. Keeping fewer numbers does not.
2. With both scans, training the whole-brain model does not pay for adjustment: plain components, as many, do as well. Training by region does, over the 84 measures.
3. With one scan, training pays in general: a little for the whole-brain code, more by region. A missing scan costs the whole-brain contrastive code nothing over the 84 measures, the others .02 to .04.
4. In three other kinds of study (five measures at once, a cut-off, only 272 people) the code trained by region stays ahead every time and the gentler adjustment helps every time. The whole-brain code's small lead
   is not shown behind a cut-off, and for lesion load alone it is not seen in the small study.

Desktop session efd5f499 (a fork of session db0ddce2). The user, 22 Dec 2026: "Set it up" (to "Set up a test of a more compact regional code?").
Rules written 22 Dec 16:28, way 1 corrected 16:40 (see Changes); both before any result on real scans. No training; saved codes; one CPU job on Run:ai. Job run 17:01 to 17:11 (the user: "Submit the job"); see Result.

## Result (22 Dec, 17:11)

**The gentler adjustment helps. Fewer numbers do not.** One start, all gates pass: "as now" repeats the saved numbers of stages 318 and 304 within 9e-15. The control
passes: a code that knows nothing leaves .638 with the gentler adjustment, .630 with nothing adjusted. `check323.py` gives the same numbers and words (3e-16).

The bias, mean of 84 measures, both scans (nothing adjusted .630):

| code | as now | gentler | 64 numbers |
|---|---|---|---|
| regional | .375 | **.288** | .387 |
| whole-brain (R_stop) | .396 | .350 | .403 |

1. **Gentler: it helps**, −.087 [−.106, −.068], seeds −.087, −.084, −.084. **64 numbers: it hurts**, but only by .012 [.010, .017], seeds +.012, +.014, +.015, just over the
   line of .01.
2. **Lesion load, both codes with the gentler adjustment.** One scan: .200 against .261, −.060 [−.092, −.032], all nine seed pairs below 0 (−.086 to −.035): **the regional
   code leaves less bias**. It clears the line of .06 by .0003, so the sign is firm but "at least .06" is not. Both scans: .181 against .201, −.020 [−.059, +.015]: **no clear
   difference**.

**Described beside it** (no verdict; `out/rule.txt`, `out/describe.txt`):

- The gentler adjustment lowers the bias in 84 of 84 measures, for either code, and corrects none too far (the lowest is +.076). For the regional code it removes 54% of the bias
  instead of 41%. One study's estimate varies by .161 instead of .150, so its typical error falls from .405 to .333.
- Reading both with the same settings is worth −.027, the lighter penalties another −.060. A hundredth gives .270 with the same typical error (.331).
- **The regional code gains about twice as much as the whole-brain code (−.046), so its lead triples:** −.021 as now, −.063 [−.075, −.048] with the gentler adjustment, lower in 83 of 84
  measures (75 as now). Its deficit on the right ventricle (+.026 [+.008, +.045]) is gone (−.014 [−.040, +.007]).
- **The cost rule overstates what is left.** Price × unread share says .345 for the regional code; .288 is found. Likely reason: the unread share also counts the noise in
  the prediction, which cancels when treatment and outcome are smoothed alike. The rule gives the size for an adjustment tuned to predict (stage 304), not the least that a code allows.
- **Seen afterwards: for lesion load the regional code can be cut, the whole-brain code cannot.** Both scans, as now: with 64 numbers the regional code still reads .632 (.675
  whole) and leaves .267 (.272 whole); the whole-brain code reads .444 (.645) and leaves .351 (.277). At 64 numbers the regional code leaves .085 less [.054, .123]. A lead,
  not a verdict: no rule asked for it.

**Against what was expected:** the gentler adjustment is inside the range (.03 to .10); 64 numbers cost .012, not .02; the lead grew to .063, not .04.

**Limits.** One study design: one confounder at a time, about 790 people to learn from, one strength of confounding and of noise. The tenth was picked on made-up codes in the same
design. The same people as in stages 304 and 318. Clear bias is left: .29 where the true effect is 1.

**What follows.** Stage 304's comparison of R_stop with the autoencoder was read with the old adjustment and should be read again with this one (done: part 2). Whether a tenth also suits other
study sizes and strengths of confounding is open. The problem is known in statistics (Speckman 1988; "regularisation-induced confounding", Hahn and others 2018: from memory,
check before citing).

## The question

Stage 318: stage 305's regional code reads more than the whole-brain code (R_stop), but a study of about 790 people loses half of that gain, because
it learns the adjustment from a noisy treatment and a noisy outcome. Can the loss be avoided without labels and without more people?

- **Way 1, fewer numbers** (what the user asked for): keep only the code's strongest components.
- **Way 2, a gentler adjustment** (added, see next section): the reader holds back less.

## Why way 2 was added: made-up codes, before the rules

Made-up codes with the real numbers of people and units, and as many directions in use as the real codes (about 75 and 40; stage 305).

- **Fewer numbers should not help.** Where noise costs a made-up code as much as it costs the real regional one, keeping 128, 64 or 32 components raises
  the bias by about .01, .02 and .04. This follows from stage 318's result: noise is expensive for the regional code because its signal sits in weak directions, and those are
  what compression drops. Stage 304 saw the same in whole-brain codes *trained* narrower: lesion load read .645, .574, .542 at 512, 256, 128 units.
- **A gentler adjustment should.** The reader picks its penalties to predict each target well. The treatment (yes or no) is the noisier target, so it is
  held back most, and what is held back in both treatment and outcome stays as bias. Reading the treatment with the *outcome's* settings removes this
  cost in made-up codes. A tenth of the penalties takes the bias lower still (−.08 to −.11 for a regional code, −.04 to −.05 for a whole-brain one), and
  one study's estimate varies no more than before (±.15). A hundredth gains little more and costs precision.
- **It is not a trick:** with a useless code (people shuffled) the full bias stays (.638 of .639 with a tenth).

The idea is old: Speckman (1988) smooths treatment and outcome in the same way for the same reason.

## The test

Stage 304's, as in stage 318: 982 people, of whom 272 were never trained on; one real measure drives a drawn treatment and outcome; 100 drawn studies a
measure; five folds; the bias left in the 272. Codes: the regional code and R_stop, seeds 42, 1, 2.

- **As now:** each target is read with its own settings (stages 304 and 318).
- **Gentler (way 2):** in each study the settings chosen for the outcome are used for the treatment too, and every penalty is a tenth of what was chosen.
- **64 numbers (way 1):** the code's 64 strongest components in their natural proportions, fitted on the 1,121 training people alone, then read as now.

## The rules (median of three seeds, 1,000 resamples of the 272 people)

1. **Does it help?** The regional code's mean bias over the 84 measures, both scans, with the way minus as now. "**It helps**" if it falls by at least
   .01, the 95% interval is below 0 and all three seeds are below 0; "**it hurts**" for the mirror image; otherwise "**unclear**". Read for the gentler adjustment (**main**) and for
   64 numbers.
2. **Does the regional code then beat the whole-brain code on lesion load?** Both codes with the gentler adjustment, stage 318's rule A: "**less bias**" if
   Δ ≤ −.06, its interval is below 0 and all nine pairs of seeds are below 0; "**more bias**" for the mirror image; otherwise "**no clear
   difference**". With both scans and with one.

**Control:** the regional code with its people shuffled knows nothing. With the gentler adjustment its mean bias must stay within .02 of the bias with
nothing adjusted. If not, way 2 is not read.

**Gates:** "as now" repeats stage 318's (regional) and stage 304's (R_stop) saved reads and biases within .002 and the bias with nothing adjusted within
1e-9; files by checksum; group results only.

**Shown beside it, no verdict:** the outcome's settings with the full penalty and with a hundredth; 32 and 128 numbers; both ways together; the whole-brain code
under each; the regional code's lead over the 84 measures; the right ventricle; how much one study's estimate varies, and its typical error.

**Expected:** the gentler adjustment helps, by .03 to .10. 64 numbers hurt, by about .02. The regional code's lead over the 84 measures grows from .021 to
about .04. Lesion load: with one scan about even odds of "less bias", because the margin is as large as the gain expected; with both scans no clear difference.

**Change, 16:40, before any real result: way 1 keeps the components' natural proportions.** The reader scales every column to the same size. Applied to
components, that makes the weakest count as much as the strongest, which is a second change on top of having fewer numbers. On made-up codes whose eight
strong directions hold everything, this alone raised the bias by .025; in natural proportions the change is −.001. On the real-like codes it made about .007 of
.027. The components are therefore turned by a fixed rotation after which every column has the same size already. The rules are as they were; the size
expected for 64 numbers went from ".01 to .05" to "about .02". Nothing else uses this step.

**Change, 16:45, before any real result: rule 1 needs a change of at least .01.** On made-up codes with nothing to gain, one data set of six was called "it hurts"
for +.009. Such a change would not matter even if it were real.

**Known before:** all of stage 318. The same people as there, so a gain is shown for this study's design, not yet elsewhere.

**What follows.** If the gentler adjustment helps, it is how a learned code should be used for adjusting, and stage 304's comparison of R_stop with the
autoencoder should be read again with it. If it does not, more people is the only lever left.

## Checks before submitting (22 Dec)

**Can rule 1 tell?** `worlds323.py`: made-up codes at the real numbers of people and units, three seeds, 6 measures, 20 studies each; six data sets of each kind.
Every word was right (18 of 18 for the gentler adjustment, 18 of 18 for 64 numbers).

| made-up code | bias as now | gentler adjustment | 64 numbers |
|---|---|---|---|
| like the real regional one: signal also in weak directions | .425 | −.090 (−.102 to −.073), it helps 6 of 6 | +.022 (+.020 to +.026), it hurts 6 of 6 |
| nothing to gain: eight strong directions | .348 | +.001 (−.003 to +.009), unclear 6 of 6 | .000 (±.001), unclear 6 of 6 |
| compact: 20 directions with signal, hundreds without | .356 | −.072 (−.082 to −.058), it helps 6 of 6 | −.037 (−.044 to −.033), it helps 6 of 6 |

So 64 numbers would show as a help if the real code were compact. One study's estimate varies a little more with the gentler adjustment (.165 against .150).

**Tests** (`test_ways323.py`, made-up people, 5 pass): "as now" is stage 304's reader and estimate to rounding; with the outcome's settings and full penalties the
outcomes are predicted as before; a code that holds the measure leaves no bias and a useless one leaves all of it, whatever the way; components come from the
training people alone and keep their proportions; a changed saved number fails the gate; a failing control stops the gentler adjustment being read. The
independent check (`check323.py`, plain NumPy) repeats every number within 1e-15.

**Can the control fail by chance?** Eight useless codes at the real size (6 measures, 20 studies): with a tenth of the penalties the bias differs from the bias with nothing
adjusted by +.0006 on average, spread .008, at most .012. The margin of .02 is wide enough (the real job averages 84 measures and 100 studies). With a hundredth the
spread is .019, one more reason not to rest on it.

**Rehearsal** (`mock_s323.sh`, the real submit script, job and watcher on made-up people, final files): submitted, watched, copied back; killed half-way it keeps the finished
parts and gives the same report; a failed part, a wrong code file and a subject ID in a log are each refused; a second submission is refused. Its own control failed
(.694 against .673) because it has six measures, ten studies and 430 people.

## Files

- `ways323.py`: the job's code (`part`, `join`, `rule`, `list`). `job_s323.sh`: the job, 62 parts, 8 at a time. `submit_s323.sh`: checks, submits, starts `wait_s323.sh`
  (`DRY=1`: checks only). `checks.txt`: the checksums the tests and the rehearsal ran on.
- `check323.py`: gate, control and rules again from the saved parts, without the job's code. `worlds323.py`, `test_ways323.py`, `mock_s323.sh`: the checks above.
- On the cluster: `stage323/`, `adni/stage323/`, `adni/logs/stage323.log`; job name `burden-s323`.

## What the job costs

One CPU job, 16 to 32 cores, no GPU, nothing trained: about 15 to 30 minutes. The parts that are done are kept if the cluster restarts it.

# Part 2: the autoencoder and plain components, read the same way

## Result of part 2 (22 Dec, 22:38; job `burden-s323b` 22:30 to 22:36, the user: "Submit the job")

**Stage 304's answer holds with the gentler adjustment: with one scan the autoencoder leaves more lesion bias than R_stop, with both scans there is no clear difference. New: with both
scans, 512 plain principal components of the scan, without any training, do as well as R_stop.**

Both codes gentler. Bias left, of .630 with nothing adjusted; Δ = the rival minus the other.

| pair | reading | rival | other | Δ | seed pairs | word |
|---|---|---|---|---|---|---|
| 1: autoencoder, R_stop | lesion load, one scan | .369 | .261 | +.108 [+.072, +.144] | +.093 to +.130 | **more bias** |
| | lesion load, both scans | .231 | .201 | +.030 [−.003, +.069] | +.013 to +.064 | no clear difference |
| | 84 measures, both scans | .343 | .350 | −.007 [−.016, +.003] | −.011 to −.001 | no clear difference |
| 2: plain, whole scan; R_stop | lesion load, one scan | .348 | .261 | +.087 [+.054, +.128] | +.082 to +.105 | **more bias** |
| | lesion load, both scans | .202 | .201 | +.001 [−.034, +.040] | −.002 to +.009 | no clear difference |
| | 84 measures, both scans | .353 | .350 | +.003 [−.008, +.015] | +.001 to +.004 | no clear difference |
| 3: plain, by region; regional code | lesion load, one scan | .344 | .200 | +.144 [+.104, +.183] | +.137 to +.165 | **more bias** |
| | lesion load, both scans | .188 | .181 | +.007 [−.028, +.051] | +.007 to +.023 | no clear difference |
| | 84 measures, both scans | .342 | .288 | +.054 [+.042, +.065] | +.052 to +.054 | **more bias** |

Natural proportions are the better scaling everywhere but in pair 3 with one scan. Gate and control pass (.638 of .630). `check323b.py` finds the same within 4.4e-16. No subject ID in any output.

**What it means.** For adjustment, training pays in two places: with one scan, and region by region over the 84 measures (77 of 84). The whole-brain contrastive code has no lead over plain
components once both scans are there, so the paper claims none. As now it seemed to have one (.396 against .441, +.045 [+.033, +.059], "more bias"), probably because plain components keep much of their content
in weak directions, which the usual penalties hold back.

**Against what was expected:** all but one as expected. Pair 2 over the 84 measures was expected at +.02 to +.05 (unsure) and is level.

**The check on stage 317.** Mean R² of the 84 measures as now, as it read them and in natural proportions: W512 .316 → .358, +.042 [+.026, +.056], **over the line, to be read again**; P32 .344 →
.355, +.011 [+.003, +.019], under it. Its verdict that regions without training are ruled out rests on P32 and stands: the regional code reads .453, +.098 [+.080, +.116] above P32 in natural
proportions. Its line that training helps on the whole brain too is too strong: here R_stop's lead over W512 falls from +.067 to +.026 [+.003, +.048]. Regions do not help plain components at all (−.003
[−.012, +.004]). Its session (db0ddce2) was told on 22 Dec, 23:14.

**Seen afterwards, no rule:**
- The one-scan lead is largest on T1, where lesions are faint: autoencoder minus R_stop +.139 [+.085, +.184] on T1, +.083 [+.042, +.133] on FLAIR; plain by region minus the regional code +.219
  [+.168, +.278] and +.076 [+.026, +.127]. That fits a T1 code that learned about lesions from being paired with FLAIR; nothing here tests it.
- With one scan only lesion load and the right ventricle were read. Whether training also pays with one scan over the 84 measures is not known. On the ventricle no pair differs.
- A hundredth of the penalties: autoencoder .328, R_stop .328, plain whole .322, plain by region .312, regional .270.

**Limits.** One study design. The autoencoder and R_stop differ in their whole recipe, not only the loss. Plain components are one copy, not three seeds.

## Rules

Rules written 22 Dec 17:21, before any of these codes was read with the gentler adjustment. The user: "Set it up" (to "Redo the whole-brain against autoencoder
comparison with the gentler adjustment?"). No training; saved codes; one CPU job.

## The question

Stage 304 compared the contrastive whole-brain code (R_stop) with the autoencoder (ae512) under the usual adjustment. Does its answer hold with the gentler one?
The gentler adjustment draws on weak directions, so a second question belongs with it: do the trained codes beat plain components of the scan that have *as many*
numbers? Stage 304's plain rival had 64 a scan.

| pair | rival | against | numbers a scan |
|---|---|---|---|
| **1 (asked for)** | the autoencoder ae512, seeds 42, 1, 2 | R_stop | 512 each |
| 2 | the scan's 512 strongest principal components (stage 317's W512) | R_stop | 512 each |
| 3 | the 32 strongest of each of the 16 regions (stage 317's P32) | the regional code | 512 each |

R_stop's and the regional code's numbers are part 1's. **Plain components are read both ways**: in their natural proportions (part 1's fixed rotation, scan by scan, and
region by region for P32), and with every component scaled to the same size, as stage 317 read them. The rival is whichever leaves less bias, reading by reading, so a lead of a
trained code cannot come from the scaling.

## The rule

Both codes of a pair with the gentler adjustment. Δ = the rival's bias minus the other's, medians of the seeds, part 1's resamples. "**More bias**" if Δ reaches the line, its
95% interval is above 0 and so is every pair of seeds; "**less bias**" for the mirror image; otherwise "**no clear difference**". Three readings a pair:

- lesion load with one scan (T1 and FLAIR averaged), line .06: stage 304's R3;
- lesion load with both scans, line .06;
- the mean of the 84 measures, both scans, line .02.

**Control:** the autoencoder's code with its people shuffled must keep its mean bias within .02 of the bias with nothing adjusted. If not, nothing here is read.

**Gates:** "as now", the autoencoder and the scan's 64 main patterns repeat stage 304's saved reads and biases within .002, and the bias with nothing adjusted is the same for every
code within 1e-9; files by checksum; group results only.

**Shown beside it, no verdict:** the same pairs as now; the 64 main patterns; same settings and a hundredth; the right ventricle; reads, cost rule, spread, typical error.

**A check on stage 317:** it read W512 and P32 with every component scaled to the same size. The job reads both ways. If natural proportions read the 84 measures better by .02 or
more (mean R², as now), its "regions without training are ruled out" has to be read again, and its session is told.

## Known before

With the usual adjustment (stage 304), autoencoder and R_stop: lesion load with one scan .405 and .290 (+.114 [+.081, +.150], "the autoencoder costs more"); with both .304 and
.277 (+.027 [−.004, +.057]); the 84 measures .404 and .396 (+.008 [−.001, +.017]). The 64 main patterns: .419 with one scan, .278 with both. With the gentler adjustment R_stop leaves
.261, .201 and .350, the regional code .200, .181 and .288 (part 1). Both whole-brain codes use about 40 directions. The two models differ in their whole recipe, not only in the
loss (stage 304, check V), so no reading here says what the *loss* does.

**Change, 17:24, before any real result:** plain components were first to be read in natural proportions only. On made-up data these read worse than equal sizes when the weak
components hold as much signal as the strong ones, and better when they hold none. Which is true of the scans is not known, so the plain rival gets the better of the two.

**Expected:** pair 1: more bias with one scan, by about .10 (fairly sure); no clear difference with both, nor over the 84 measures. Pair 2: more bias with one scan; with both, no
clear difference on lesion load and more bias over the 84 measures, by .02 to .05 (unsure). Pair 3: more bias over the 84 measures, by about .05; lesion load unsure.

| Outcome of pair 1 | What it means |
|---|---|
| One scan: more bias; both: no clear difference | Stage 304's answer does not depend on how the code is used. |
| One scan: no longer clear | Part of the contrastive lead was the old adjustment; the one-scan sentence leaves the paper. |
| Both scans: more bias | The usual adjustment hid a lead; it can be claimed for these two models, not for the loss. |
| Less bias anywhere | The autoencoder is the better code to adjust with there, and the paper says so. |

Pairs 2 and 3 (added 17:30, before any result): "more bias" means training brings something for adjustment that as many plain components do not. "No clear difference" or "less
bias" means it does not, and the paper claims no gain from training on that reading. The better of the two scalings is picked on the same people, which favours the plain rival a
little.

## Checks of part 2, before anything is submitted

- **Can the words tell?** (`worlds323b.py`, ten made-up data sets at the real numbers of people and units, one code against three rivals, gentler adjustment.) The same content laid out alike, and the same content with its weak
  directions weaker still: "no clear difference" in 10 of 10 for the mean (Δ +.004 on average, at most +.016 against the line of .02) and in 60 of 60 single measures each. A rival that misses a third
  of the content: "more bias" in 10 of 10 for the mean (Δ +.106), in 35 of 60 single measures, because the missing third matters to some measures and not to others.
- **Tests** (`test_codes323.py`, made-up people, 4 pass): the words at their borders; the rotation keeps every distance between people and makes a block's columns equally large, so the
  reader's scaling leaves the components in proportion; files to words end to end, with the independent count (`check323b.py`) the same to rounding; a changed saved number of the
  autoencoder or of the 64 patterns, or a control that strays, stops the reading.
- **On the real saved files:** the seven code files list the same people in the same order (compared by checksum). The new script's functions repeat part 1's numbers for both trained
  codes and stage 304's for the autoencoder as now.
- **Rehearsal** (`mock_s323b.sh`, the real submit script, job and watcher on made-up people): passed at 17:47 in seven minutes. Killed half-way, a failed part, a wrong code file, a planted
  subject ID and a second submission are all handled. Its first run failed at the last comparison: the report printed the gate's rounding noise (5.8e-15 against 5.7e-15), which differs from run
  to run. It now prints nothing finer than 1e-12; tests and rehearsal were run again on the changed file.

**Files:** `codes323.py` (parts, join, rule), `check323b.py`, `worlds323b.py`, `world323b.py`, `test_codes323.py`, `job_s323b.sh`, `submit_s323b.sh`, `wait_s323b.sh`, `mock_s323b.sh`,
`checks_b.txt`. `ways323.py` is part 1's, unchanged. **Cost:** one CPU job, 54 parts, about five minutes once it has a node, going by part 1's pace; no GPU.

# Part 3: one scan, all 84 measures

## Result of part 3 (22 Dec, 23:26; job `burden-s323c` 23:13 to 23:25, the user: "Submit the job")

**With one scan, training pays over all 84 measures, not only for lesions. The gain is small for the whole-brain code and larger by region.**

Gentler adjustment, mean of the 84 measures, T1 alone and FLAIR alone averaged. Δ = the rival minus the trained contrastive code; the line is .02.

| pair | rival | other | Δ | seed pairs | measures | word |
|---|---|---|---|---|---|---|
| 2: plain, whole scan; R_stop | .379 | .354 | +.025 [+.011, +.039] | +.020 to +.027 | 66 of 84 | **more bias** |
| 1: autoencoder; R_stop | .380 | .354 | +.026 [+.015, +.038] | +.017 to +.028 | 71 of 84 | **more bias** |
| 3: plain, by region; regional code | .375 | .306 | +.069 [+.056, +.080] | +.065 to +.070 | 82 of 84 | **more bias** |

The answer is pair 2's word: training pays in general with one scan. It is just over the line. Without lesion load the three are +.024, +.025 and +.068: lesions do not make it. Gates pass (lesion load
and the ventricle repeat parts 1 and 2 to rounding), the control passes (.638 and .637 of .630), `check323c.py` finds the same within 4.9e-16, no subject ID in any output.

**What a missing scan costs** (one scan minus both; shown beside, no verdict): R_stop **+.004 [−.002, +.011]**, regional +.018 [+.014, +.022], plain whole +.026 [+.021, +.031], plain by region +.033
[+.027, +.039], autoencoder +.037 [+.027, +.045]. Over the 84 measures R_stop adjusts as well from one scan as from two; the others need the second. That is why part 2 saw no lead with both scans. On lesion
load R_stop does lose (.201 to .261).

**Against what was expected:** all three words as expected. Pair 1 is a little smaller than expected (.03 to .04), pairs 2 (.02 to .05) and 3 (.07) as expected.

**Seen afterwards, no rule:**
- The lead over plain components is larger on FLAIR (+.033 [+.019, +.055]) than on T1 (+.015 [+.002, +.028], "no clear difference"). For lesion load it is the other way round (T1 +.126, FLAIR +.048, part
  2). So each scan's code gains most on what the other scan shows best, as if it had learned it from the pair. Nothing here tests that.
- The regional code with one scan (.306) leaves less than the others with both: autoencoder .343, −.038 [−.049, −.026]; plain by region .342, −.036 [−.046, −.025]; plain whole .353, −.048 [−.060, −.034].
  On lesion load they are level (.200 against .231, .188, .202).
- R_stop with one scan (.354) equals plain components with both (.353), over the 84 measures; on lesion load not (.261, .202).
- As now pair 2 is +.062 [+.049, +.078]: the gentler adjustment takes more than half of it away. By kind of measure it is alike: volumes below the cortex +.031, cortical volumes +.024, cortical areas +.015
  [−.003, +.038].

**Seen while setting up part 4 (23 Dec, 00:11): the intervals of pairs 2 and 3 are somewhat too narrow.** Plain components are one copy against three seeds. In 18 made-up studies of this size equal codes, one copy against three,
differed by up to 1.5% of the unadjusted bias (.010), and half an interval was 1.1 where 1.7 was needed: the resampling covers the people the bias is read in, not those the adjustment is learned from.
Allowing for that, pair 2's interval is about [+.009, +.040] instead of [+.011, +.039]. No word changes: its lead of .025 is well beyond .010, and pair 3's leads are larger still.

**What the paper can say** (parts 2 and 3 together): with one scan the contrastive codes leave less bias than an autoencoder or as many plain components; with both scans only the code trained by region does, and not for lesion load. Part 4 narrows this for the whole-brain code.
**Limits.** One study design. The models differ in their whole recipe, not only the loss. The whole-brain gain is small (.025 of .379).

## Rules

Rules written 22 Dec 22:47, before any code or any of these numbers. The user: "Set it up" (to "Test whether training also pays with one scan across all 84 brain measures?"). No training; saved
codes; one CPU job.

## The question

Part 2 found that training pays for adjustment with one scan, but only lesion load and one ventricle were read that way. With both scans, 512 plain components do as well as R_stop over the 84
measures. **With one scan, does training pay over all 84 measures, or only for lesions?**

## What is read

T1 alone and FLAIR alone, 512 numbers each, over the 84 measures, by the scripts of parts 1 and 2 as they are (`ways323.py` for R_stop and the regional code, `codes323.py` for the autoencoder and
the plain components in both scalings). Same people, drawn studies, folds, resamples and gentler adjustment.

## The rule

The bias left, averaged over the 84 measures and over T1 alone and FLAIR alone. The three pairs of part 2, its words, its line of .02: "more bias" if Δ (rival minus the trained contrastive code)
is .02 or more, its 95% interval above 0 and so every pair of seeds; "less bias" for the mirror image; otherwise "no clear difference". The answer to the question is pair 2's word:

| Pair 2 (plain components of the scan against R_stop) | What it means |
|---|---|
| more bias | With one scan training pays in general, not only for lesions. |
| no clear difference | Only for lesions, as far as we know. The paper's one-scan sentence is about lesion load. |
| less bias | Plain components are the better code with one scan, lesions apart, and the paper says so. |

Pair 1 (the autoencoder) says whether it takes this kind of training: the autoencoder saw one scan at a time, R_stop learned from the pair. The two differ in their whole recipe, so this is about the
models, not the loss. Pair 3 (plain components of the regions against the regional code) says the same for training by region.

**Control:** the autoencoder's code with its people shuffled stays within .02 of the bias with nothing adjusted, on T1 and on FLAIR. If not, nothing is read.

**Gates:** lesion load and the right ventricle repeat parts 1 and 2's one-scan numbers for every code within .002; with nothing adjusted every measure gives part 2's bias within 1e-9; files by
checksum; group results only.

**Shown beside it, no verdict:** T1 alone and FLAIR alone; how many of the 84 agree; the mean without lesion load; the same pairs as now; what a missing scan costs each code (one scan minus both,
parts 1 and 2's numbers).

## Known before

- One scan at a time, mean R² of these 84 measures (stages 281 and 317): regional code .431, R_stop .396, autoencoder .340, plain by region .302, plain whole .279 (both plain ones scaled to equal
  sizes). R_stop reads 83 of the 84 better than the autoencoder.
- So as now a lead is expected from the cost rule, about .63 × the difference in R². What is open is whether the gentler adjustment closes it: with both scans it took pair 2 from +.045 to +.003.
- Lesion load with one scan, gentler: .200, .261, .369, .344, .348 in the same order.

**Expected:** pair 1 more bias, by .03 to .04 (fairly sure). Pair 2 more bias, by .02 to .05 (likely, not sure). Pair 3 more bias, by about .07 (fairly sure).

## Checks of part 3, before anything is submitted

- **Can the word tell?** (`worlds323c.py`, ten made-up data sets at the real numbers of people and units, each scan read alone and averaged, gentler adjustment.) The same content laid out alike: "no clear difference" in 10 of 10 (Δ +.001 on average, at most
  +.010 against the line of .02). A rival that misses a third of the content: "more bias" in 10 of 10 (+.103). A rival that misses a tenth (it reads .351 against .396, a gap like the
  autoencoder's known one): +.036 on average, "more bias" in 5 of 10. So "no clear difference" does not rule out a gap of that size.
- **Test** (`test_one323.py`, made-up people, passes): files to words end to end; the independent count (`check323c.py`) is the same to rounding; a changed saved number of part 1 or 2, a changed bias
  with nothing adjusted, or a control that strays on one scan stops the reading.
- **Rehearsal** (`mock_s323c.sh`, the real submit script, job and watcher on made-up people): passed at 23:04 in thirteen minutes on the busy PC. Killed half-way, a failed part, a wrong code file, a planted subject ID
  and a second submission are all handled.

**Files:** `one323.py` (list, join, rule), `check323c.py`, `worlds323c.py`, `world323c.py`, `test_one323.py`, `job_s323c.sh`, `submit_s323c.sh`, `wait_s323c.sh`, `mock_s323c.sh`, `checks_c.txt`.
`ways323.py` and `codes323.py` make the parts and are unchanged. **Cost:** one CPU job, 96 parts, ten to twelve minutes once it has a node, going by part 2's pace; no GPU.

# Part 4: does it hold in other kinds of study?

## Result of part 4 (23 Dec, 09:25; job `burden-s323d` 08:52 to 09:18, the user: "Submit the job")

**The code trained by region stays ahead in every kind of study. The whole-brain code stays ahead with several measures and in the small study; behind a cut-off its lead is too small to show.
The gentler adjustment helps everywhere.**

Bias left in % of the bias with nothing adjusted, gentler adjustment, mean of the 84 measures: rival / trained code, difference [95%]. Bold = still ahead (2 points or more, the interval and every pair of
seeds above 0).

| claim | old study | several | cut-off | small | the paper says it |
|---|---|---|---|---|---|
| one scan: R_stop against the autoencoder | 60.3 / 56.2, +4.1 [+2.4, +6.1] | 62.6 / 58.7, **+3.8** [+1.9, +6.0] | 78.5 / 77.3, +1.1 [+0.4, +1.8] | 63.4 / 61.0, **+2.4** [+0.6, +5.4] | for several and small only |
| one scan: R_stop against plain components | 60.1 / 56.2, +3.9 [+1.8, +6.2] | 62.6 / 58.7, **+3.9** [+1.6, +6.2] | 78.8 / 77.3, +1.4 [+0.6, +2.4] | 65.5 / 61.0, **+4.5** [+2.1, +7.3] | for several and small only |
| one scan: regional code against plain by region | 59.4 / 48.5, +10.9 [+8.8, +12.7] | 61.7 / 51.0, **+10.6** [+8.3, +13.1] | 78.7 / 72.3, **+6.4** [+5.4, +7.6] | 66.3 / 52.8, **+13.5** [+11.3, +15.9] | without naming the kind |
| both scans: regional code against plain by region | 54.2 / 45.6, +8.6 [+6.6, +10.4] | 56.3 / 47.9, **+8.4** [+6.4, +10.8] | 76.1 / 71.2, **+4.9** [+3.8, +6.2] | 63.3 / 51.4, **+11.8** [+9.4, +14.3] | without naming the kind |

**Rule 2, gentler minus as now, both scans.** R_stop: −6.6 [−8.8, −4.9] several, −5.2 [−6.2, −4.4] cut-off, −12.5 [−17.0, −9.2] small. Regional: −13.9 [−17.4, −11.1], −8.5 [−9.6, −7.6], −16.1
[−19.5, −12.7]. **It helps in all three for both codes, so it stays the paper's adjustment.**

Gates and controls pass: the old study repeats to rounding (1e-14); a code that knows nothing leaves 100.6 to 101.7%; the true measures leave −0.3, 4.5 and 0.4%. `check323d.py` finds the same numbers and words
within 8e-16. 150 parts, one start, no subject ID in any output.

**Against what was expected.** Right: all four ahead with several measures; the regional code ahead everywhere; more bias left behind a cut-off; the gentler adjustment helps in all three. Wrong, three times: the
whole-brain code against plain components was to be the likeliest to fail in the small study, and its lead there is as large as before; it was likely to hold behind a cut-off, and is not shown; the gentler
adjustment was to help least in the small study, and helps most there (as the made-up data had said before the run).

**What the paper can say** (parts 1 to 4; % of the bias with nothing adjusted):
- Adjust gently: less bias in every kind tried, by 5 to 16%.
- The contrastive code trained by region leaves less than as many plain components of the same regions, in every kind tried, with one scan (6 to 13%) and with both (5 to 12%).
- The whole-brain contrastive code leaves a little less than an autoencoder or plain components with one scan (2 to 5%) where the measures act in a straight line. With both scans it has no lead over the
  autoencoder in any kind.
- For lesion load: the regional code with one scan. The whole-brain code's lead there (part 2) should be said for the old study only; see the next point.

**Seen afterwards, no rule:**
- **Lesion load alone: the whole-brain code's one-scan lead is not seen in the small study.** Against the autoencoder +2.4 [−4.3, +10.6], against plain components −0.1 [−6.5, +6.9]; in the old study +17.3 and
  +13.9. With both scans R_stop leaves more there (−12.9 [−19.7, −4.6] and −10.2 [−17.9, −1.1]). A likely reason, not tested: it takes many people to read lesions from this code (both scans: R² .65 learned from about
  790 people, .29 from 218; autoencoder .58 and .44, regional .67 and .57). With several measures the two leads are +7.7 [+1.8, +12.2] and +3.1 [−3.3, +9.1].
- The regional code keeps its one-scan lead on lesion load: +15.0 [+7.4, +22.5] several, +25.2 [+17.9, +33.5] small. Behind the cut-off no code leads, but the coin toss put it at the lowest quarter, so that study
  says nothing about people with many lesions.
- One measure in one small study is noisy: scaled up from the made-up data, equal codes may differ by 6 to 12 points there (two standard deviations; not measured directly).
- **The regional code leaves less than the whole-brain contrastive code in every kind:** one scan +7.7, +5.0, +8.2, both scans +10.4, +5.1, +7.6 (several, cut-off, small), all intervals and seed pairs above 0. With one
  scan it leaves less than any other code does with both, in every kind (+3.4 to +11.5).
- Behind a cut-off every code removes about half as much as before. Equal made-up codes differed by up to 1.4 there (ten data sets of 6 measures), so +1.1 and +1.4 cannot be told from chance.
- With few people the reader needs plain components in natural proportions: in equal sizes they leave 75.7, not 65.5 (one scan, whole brain).
- With both scans R_stop leads plain components in the small study only (+3.3 [+0.8, +6.6]).

**Limits.** The same 982 people, scans, 84 measures and reader throughout; treatments and outcomes are drawn, not real. The lead over the autoencoder in the small study is just over the line of 2.

## Rules

Rules written 22 Dec 23:38, before any result on real scans. The user: "Set it up" (to "Set up a check that this holds in other kinds of study?"). No training; saved codes; one CPU job.
**Submitted 23 Dec 08:52** (`burden-s323d`; the user: "Submit the job").

## The question

Parts 1 to 3 rest on one kind of study: one brain measure at a time drives who is treated and how they do, in a straight line, and the adjustment is learned from about 790 people. Two things the paper
wants to say come from it. Do they hold in other studies?

1. With one scan the contrastive codes leave less bias than an autoencoder or as many plain components; with both scans the code trained by region does.
2. The gentler adjustment beats the usual one.

## Three other kinds, each with one thing changed

| kind | what changes |
|---|---|
| **several** | Five measures at once: each of the 84 with four others drawn at random. Each raises or lowers both the chance of treatment and the outcome, by random amounts that differ between the two. (Drawn again until the two sums correlate at .5, or there is little bias to remove.) |
| **cut-off** | The measure only counts beyond a cut-off: the highest quarter of the people differs from the rest, or the lowest (a coin toss fixed by the measure's name). |
| **small** | Only the 272 people no code was trained on, with the very studies of parts 1 to 3. The adjustment is learned from about 218 people at a time. |

All else as before: the 84 measures, the S-curve for treatment, a true effect of 1, the noise, the reader, the folds (redrawn for the 272), the resamples, the codes, the bias read in the 272. 50 drawn
studies a measure instead of 100 in the first two. The numbers are the bias left as a **percentage of the bias with nothing adjusted**, because the kinds differ in how much bias there is.

## The rules

**Rule 1, the codes** (gentler adjustment, mean of the 84). Four claims: with one scan (T1 alone and FLAIR alone averaged) R_stop against the autoencoder, R_stop against plain components, the regional
code against the regions' plain components; with both scans the last pair again. In each kind the trained code is

- **still ahead** if it leaves less bias by 2 points or more, with the 95% interval and every pair of seeds on that side of 0;
- **behind** if the same holds the other way round;
- **not shown** otherwise.

| in the three kinds | what the paper says |
|---|---|
| still ahead in all three | the claim, without naming the kind of study |
| still ahead in some, behind in none | the claim, for those kinds |
| behind in one or more, or ahead in none | the claim for the old study only, and that it does not carry over |

**Rule 2, the gentler adjustment** (R_stop and the regional code, both scans; gentler minus as now): it **helps**, **hurts** or is **not shown**, by the same three words. If it helps in all three for both
codes it stays the paper's adjustment. Where it does not, the paper says so.

**Why 2 points, and not part 3's line** (.02 of .63, 3.2 points). That line asked whether a gain is worth having. Here the question is whether the same lead is seen again. The whole-brain leads were 4
points, so with that line a third of the checks would fail by chance even if nothing changed. Two points is the most that equal codes differed by in 40 made-up small studies (see Changes).

**Read only if:** (gate) the new script repeats parts 1 to 3's numbers for lesion load and the right ventricle, every code and scan, within .002, and the small study's bias with nothing adjusted within
1e-9; files by checksum; group results only. In each kind: (control) a code that knows nothing leaves the bias within .02 of nothing adjusted, for every scan; (solvable) adjusting for the true measures
leaves at most 15% of the bias. A kind that fails either is not read.

**Changes, 22 Dec 23:49, before any result on real scans**, both from made-up data (`worlds323d.py`):
- The first version had no smallest size. In 40 made-up small studies with equal codes the word was then wrong 8 times in 80: when one copy meets three, as for plain components, the interval is too
  narrow (half width 1.2 points, it should be 1.9), because it covers the people the bias is read in, not those the adjustment is learned from. With 2 points it is wrong once in 80.
- The first version asked the true measures to leave at most a tenth. Behind a sharp cut-off the smooth reader leaves 8% even with the true measure (at most 12%), so the limit is 15%.

**Shown beside, no verdict:** the two whole-brain pairs with both scans; T1 and FLAIR alone; in how many of the 84; what each code reads; how much one study's estimate varies and its typical error.

**Expected.** *Several:* all four still ahead (fairly sure). *Small:* the regional code still ahead (fairly sure); the whole-brain code against plain components is the likeliest to fail, because with few
people the reader leans on the strongest components and those are what plain components keep. *Cut-off:* more bias left by every code; the regional code still ahead (fairly sure), the whole-brain code
likely. The gentler adjustment helps in all three, least in the small study.

## Checks of part 4, before anything is submitted

- **Can each kind be adjusted for, and can the words tell?** (`worlds323d.py`, ten made-up data sets at the real numbers of people and units, one scan, gentler adjustment; in % of the bias with
  nothing adjusted.) The true measures leave 1% (several), 8% (cut-off) and −1% (small); a code that knows nothing leaves 100 to 101%. The gentler adjustment helps
  in all three there too, by 5, 4 and 9 points: most in the small study, where I had expected least. **Equal codes, read as the job reads them** (24 measures, both scans): called different once in 80 in
  the small study (2.0 points at most) and never in 18 in a study of the old size (1.5 at most, one copy against three). **A code missing a tenth of the content** (about the whole-brain code's lead, 3 to 4
  points) is caught in 5, 4 and 4 of 10, on 6 measures and one scan; the real test has 84 measures and two scans, so it should do better, but "not shown" does not rule out a lead of that size. The ten
  data sets ran before the two changes to the rules; the final version repeats one of them within 2e-11.
- **Tests** (`test_studies323.py`, pass): what drives each kind is what the table says; the drawn studies have a true effect of 1 and repeat stage 304's where they should; files to words end to end on
  made-up people; the independent count (`check323d.py`) is the same to rounding; a changed saved number of parts 1, 2 or 3 stops the reading; a kind whose control or true measures stray is not read.
- **Rehearsal** (`mock_s323d.sh`, the real submit script, job and watcher on made-up people): passed on 23 Dec, 00:11, in twelve minutes on the busy PC. Killed half-way, a failed part, a wrong code file, a planted subject ID
  and a second submission are all handled.

**Files:** `studies323.py` (list, part, join, rule), `check323d.py`, `worlds323d.py`, `world323d.py`, `test_studies323.py`, `job_s323d.sh`, `submit_s323d.sh`, `wait_s323d.sh`, `mock_s323d.sh`,
`checks_d.txt`. `ways323.py` (the adjustment) and `codes323.py` (the codes and pairs) are unchanged. **Cost:** one CPU job, 150 parts, 20 to 35 minutes once it has a node; no GPU.
