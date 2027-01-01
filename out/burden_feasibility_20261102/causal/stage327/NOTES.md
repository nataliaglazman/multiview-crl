# Stage 327: does training on pairs from two visits lose what changes in particular, or only detail in general?

Claimed 23 Dec 2026 at 08:59 GMT; rules written 23 Dec at 09:23 and changed at 09:35 GMT (last section), both before any checkpoint
was read for this stage. Desktop session c01440f5. The user, asked "Do you want me to write the rules for that test and then submit
it as one CPU job on the Run:ai cluster?": "Run the test". So: stage 319's saved models, no training, one CPU job, totals only.

## Why

- Stage 319 trained two arms on the same people. **S** pairs the T1 and FLAIR of one visit. **F** pairs the T1 of one visit with
  the FLAIR of another visit at least two years away.
- Its question was steadiness, and the answer was no difference. But F's codes followed a person's own changes less well: a slope of
  .55 against .66, a fall of 17%. That was described there, not ruled on: 120 people, no interval.
- Two readings of that fall:
  - **In particular.** Pairs from two visits share only what lasted, so F drops what changes. This is what theory says should happen.
  - **In general.** F reads all anatomy a little less well (M .258 against .280), for example because it stops earlier. Then change
    is lost with everything else.

## What is measured

Each code (512 numbers a scan) is read near its run's stopping point: the average over the stop and two checkpoints either side (500
steps).

- **C, a person's own change.** The slope of the read change on FreeSurfer's change between two visits, averaged over brain,
  ventricles, hippocampus and white-matter lesions and over both scan types. As in stage 319. (Cortical thickness is left out: its
  measured change is no larger than FreeSurfer's own error.)
- **How well each of 192 FreeSurfer measures is read between people** (held-out R², everyone in the bank whom neither arm trained on).
- **How much each measure changes**, fixed from FreeSurfer's own repeated scans before any code was read (`rates327.py`, `rates.csv`;
  3,228 people): the share of its spread between people that stage 319's two visits do not share. It is .042 to .093 in the third that
  changes most (white matter, ventricles, hippocampus, temporal thickness) and .010 to .028 in the third that lasts (mostly regional
  surface areas).

**Why reading between people answers the question.** A network sees one scan at a time. It cannot tell a person's change from a
difference between two people. If F drops a feature because it changes, that feature must also read worse between people, while
features that last must hold.

**New people.** Stage 319's 120 people are where the fall was seen. So 202 more people are added whose other visit is one to two years
away; neither arm trained on any of them. `near327.py` prepares their scans with stage 319's script, unchanged. Built 23 Dec at 09:40, before the job:
182 of the 202 are kept (20 have visits that do not line up); 120 of the 202 have FreeSurfer's values at both visits, which C needs.

**Every interval** is the gap averaged over three seeds ± 2 standard errors, and holds two noises: the people's (resampled) and the
runs' (how far two runs of one arm lie from each other, read the same way, divided by √3).

## Rules

**Rule A: is the fall real?** C, F minus S, in the new people alone. Over one year FreeSurfer's error is a larger part of the measured
change, so every slope is lower there; the fall is therefore judged as a share of S's slope in the same people.

| verdict | condition, read in this order |
|---|---|
| **less than half of stage 319's** | the interval lies above −8.4% of S's slope (half of stage 319's 16.8%) |
| **there in the new people too** | the interval is below 0 |
| **unresolved** | anything else |

**Rule B decides: is the loss particular to what changes?** Among measures of the same kind (volume, cortical volume, area, thickness)
that are read equally well, do those that change more lose more? One fit over the 192 measures: F minus S = a constant per kind +
strength + strength² + (share that does not last) × d. The number is d × the difference in that share between the third that changes
and the third that lasts: **the extra loss of what changes**, in R².

| verdict | the interval |
|---|---|
| **what changes in particular** | is below 0 and reaches below −.02 |
| **a little more of what changes, too little to be the main reason** | is below 0 and stays above −.02 |
| **no more of what changes than of the rest** | holds 0, or lies above it, and stays above −.02 |
| **unresolved** | holds 0 and reaches below −.02 |

**Together:** if A says the fall is there, B says which reading holds: *in particular*, or (third row) *in general*. If A says less than
half, the lead was mostly those 120 people, and B stands alone.

Why .02: in the made-up worlds, when dropping what changes is the whole story, the extra loss (as a share of the reading) is about .6
of the fall in C (.65 and .50 in the two far-visit rows below). All of stage 319's 17% would then need an extra loss of about .035 to
.04 at ADNI's reading levels. Half of that is
.02: a smaller one cannot be the main reason.

## Gates (a failure stops the reading)

1. The codes at the stops are stage 319's own exports: largest relative difference of a person's code at most .01.
2. Anatomy M at the stops repeats stage 319's within .005.
3. The five change slopes at the stops, with stage 319's readouts and people, repeat stage 319's within .02.
4. The new people's first visits, prepared again, give nearly the bank's codes: correlation of .90 or more at every checkpoint.
5. `near327.py check` passes on the new people's scans; people whose two visits do not line up are left out, as in stage 319.

## Plain explanations, named before any result

- **Strong features fall more.** A general loss does not hit strong and faint features alike. Rule B compares equal strengths.
- **The kind of measure.** Thickness changes most, areas least, and a scan's contrast matters more for thickness. Rule B compares
  within a kind.
- **Less training.** F stops earlier (steps 3,750, 3,250 and 4,000 against 5,750, 5,250 and 4,000). Described: S at the point of its
  own learning curve where it reads the lasting measures as well as F does (every checkpoint from 250 to 6,000).
- **The people the lead came from.** Rule A uses only new ones.
- **Noise between runs.** Three runs an arm. It is in every interval.
- **The scanner inside FreeSurfer's change.** A new scanner shifts FreeSurfer's values as well as the picture. S may follow that
  shift, while F has learned to ignore the scanner. Then F would follow "change" less and lose no biology. So C is also given for
  people whose scanner model stayed the same (described): the fall must hold there.

Described only: all of the above, stage 319's people, everyone together, each change measure alone, rule B without the kinds and within
each kind, equal steps, the untrained networks.

## What was known before the rules

Stage 319's numbers at the stops, for its 120 people: the change slopes, and M over all 192 measures. Nothing about how any single
measure is read, any other checkpoint, or the new people. For the design only, another model's saved totals were looked at (stage 317's
R_stop): it reads the lasting third at .30 and the changing third at .35 on average, with wide overlap, so equal strengths exist.

## What was checked first, on made-up data

Small networks trained by the same loss at this stage's numbers of people, three seeds an arm (`prior/`). In the worlds below what
changes is strong in the picture and partly readable from what lasts, and what lasts runs from strong to faint (`toy327c.py`, 12
worlds a row). The fall in what changes, F minus S:

| what F is trained on | at the stops | where S reads what lasts as well | rule B's number | called |
|---|---|---|---|---|
| fewer people (a general loss only) | −.023 | −.010 | **.000** | 0 of 12 |
| noisier scans (a general change only) | +.024 | +.015 | **−.001** | 0 of 12 |
| the same as S, from another start (no difference; 8 worlds) | −.001 | +.002 | **−.001** | 0 of 8 |
| far visits, correlation .95 as in ADNI | −.012 | −.012 | **−.011** | 3 of 12 |
| far visits, correlation .80 | −.047 | −.051 | **−.053** | 12 of 12 |

- Only rule B's number is right in every row, and none of the 32 worlds without a particular loss is called one (`prior/worlds.txt`).
- **What three runs an arm can settle.** With no particular loss, rule B's words were *no more than of the rest* in 20 of 32 worlds and
  *unresolved* in 12. With a loss as small as ADNI's own changes predict (−.011), they were *in particular* in 3 of 12, *no more* in 2
  and *unresolved* in 7. With one large enough to explain stage 319's fall (−.053), they were *in particular* in 12 of 12.
- The whole job ran on made-up people in a copy of the cluster's folder (`mock327.sh`): same codes as stage 319's export, same M and
  slopes as its scorer.

## Expected (written before any result)

- Rule A: the fall is there in the new people too, or unresolved.
- Rule B: *no more of what changes than of the rest*, or unresolved. The measures that change most still share about 95% of their spread between two visits,
  so theory gives an extra loss near .01 at most, too small to be the main reason for a fall of 17%.
- If B says *in particular*, far pairs drop much more than FreeSurfer's changes explain, and the scanner is the first thing to look at.

## What this stage cannot tell

- Whether what F loses is biology. FreeSurfer's change holds its own errors and the scanner's.
- Anything about larger changes or longer gaps. Stage 321 does that on simulated scans.
- If F loses detail in general, this stage does not say why.

## Submitted

23 Dec 09:41 GMT, one CPU job on Run:ai (burden-s327, 16 to 32 cores, nodes h1 to h3 left out), after `checks.txt` and a dry run. The
new people's scans were copied to the user's own cluster checkout (`adni/stage327/near/`); codes stay there, and totals come back.

## Changed before any result, 23 Dec 09:35 GMT

The first rules (09:23) set F against S where S reads the lasting third equally well, and ruled on C and on the changing third there.
In made-up worlds near ADNI's readings this blamed what changes for a general loss (−.010 with fewer people), because what changes was
stronger in the picture. So the comparison is now measure by measure at equal strength (rule B); the first one is described only. C no
longer decides between the two readings, because both predict that it falls; it now asks whether the fall is real (rule A).
At 09:40 rule B's words were made to hold also where F loses nothing at all; its numbers did not change.

## Read on 23 Dec at 11:07 GMT: F loses both, and about a third of the loss is particular to what changes

The job ran from 09:41 to 11:01. All five gates pass: codes equal to stage 319's to about 1e-6, the same anatomy and slopes, and the new
people's first visits prepared again agree at .983. (`rules.txt`, `score.json`.)

| rule | F minus S | verdict |
|---|---|---|
| **A**: change slope C, new people | **−.064 [−.115, −.014]** (.480 → .416, −13%); seeds −.060, −.090, −.044 | **the fall is there in the new people too** |
| **B**: extra loss of what changes, at equal strength | **−.007 [−.011, −.002]**; seeds −.009, −.005, −.006 | **a little more of what changes, too little to be the main reason** |

- **In numbers.** The 64 measures that change most are read .021 less by F (.328 → .307 [−.031, −.011]). Measures that last, of the same
  kind and strength, lose .015 [.004, .025] of that too. The other .007, about a third, is extra.
- **C in the new people** rests on the 105 to 111 of the 182 who have FreeSurfer's values at both visits.
- **Against what was expected.** A as expected. For B, *no more than of the rest* or unresolved was expected, with an extra loss of at most
  about .01 from theory. It is .007, and the interval just clears 0.

**The plain explanations:**

- *Strong features, kinds of measure*: rule B holds both equal. The extra loss is negative in each kind alone (−.003 to −.010), though only
  the volumes' interval clears 0.
- *Less training*: S reads what lasts as well as F already at steps 3,000, 2,750 and 1,750. There, F still follows change less, by two
  thirds of the fall (−.060 [−.098, −.022]). In the new people alone this is not clear (−.037 [−.086, +.013]).
- *The people the lead came from*: −16% in stage 319's people, −13% in the new ones.
- *The scanner*: where the scanner model stayed the same, the fall is the same size (−.077 [−.111, −.043], −13%). So it is not S following
  scanner changes. F's training pairs did include changes of scanner, and this test cannot say what those taught it.

### Looked at after the verdict (`after327.py`, `after.txt`): described, not ruled on

- **Training on far pairs does not teach the code to follow change.** Gained between the first 1,000 steps and steps 5,250 to 6,000:

| | S | F |
|---|---|---|
| what lasts, R² | +.031 | +.025 |
| what changes, R² | +.024 | +.007 |
| change slope C | **+.052 [+.020, +.084]** | **−.018 [−.055, +.019]** |

  F minus S for C: −.070 [−.104, −.036]; in the new people alone −.044 [−.084, −.004].
- **The extra loss is there all through training.** At equal steps it is −.005 to −.009 in six blocks of 1,000 steps, and every interval is
  below 0. The general part is clear only after step 4,000. So at equal training the extra part is about half of the loss (40% to 77%). At
  the stops it is a third, because F also stops earlier.
- **It does not rest on a few regions.** Resampling the 108 regions gives −.009 to −.004; leaving out any one, −.007 to −.006; leaving out
  the 20 measures that change most, −.006.
- **Between people the loss hardly shows.** F reads the ventricles only 2% less between people, but follows their change 13% less
  (hippocampus 5% and 16%, lesions 7% and 17%). Probably because much of a person's ventricle size can be read from anatomy that lasts.

**A weak point in rule B's words.** The .02 line came from made-up worlds where the loss between people was about .6 of the fall in C. For
the three measures above it is only .2 to .4. So "too little to be the main reason" rests better on the share itself: a third of the loss,
14% to 49% over resampled people, and 54% at the most.

**What it means:**

- The theory's prediction shows on real scans: pairs from two visits drop what changes. The effect is small, because about 95% of the
  spread between people is the same at both visits. On simulated scans with large changes (stage 321) what changed was dropped entirely.
- **Same-visit pairs stand.** Pairs from two visits give no steadier code (stage 319), read anatomy 5% to 8% less, and follow a person's
  own change 13% to 16% less.
- To test whether a code follows change, measure change itself. Reading between people hides most of the loss.

**Left on the cluster:** codes of the 147 checkpoints and the new people's scans (`adni/stage327/`).
