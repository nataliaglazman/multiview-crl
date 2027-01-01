### Stage 313: at 1 mm, what does the contrastive loss alone keep, and does a narrower code lose it? (training; claimed 22 Dec 12:19, rules written 22 Dec 12:21, before any of its code, runs or results; desktop session 0cb0e764)

The user (22 Dec): "okay let's train the matching 512 autonecoder and also the second contrastive model at decreasing
widths (256, 128, 64)". This came after an offer to repeat stage 311's test with a fairer cut on the saved codes. That cut
is built into the scoring here.

- **Why.**
  - Stage 311: the main 1 mm contrastive code keeps .040 of fine detail that the 1 mm autoencoder misses. But those two
    models differ in input, network, moves, batches and training length, so it says nothing about the loss.
  - The second contrastive model (R1) has .031 of its own. It has no partner in which only the loss differs.
  - Stage 309 has such a pair at 2 mm: each model holds something the other lacks, and the contrastive extra shows in one
    scan type only. It also found that an autoencoder can hold content in its code for the *other* scan type. Stage 311
    did not take that out.
- **Known before these rules:** every result in HANDOFF and the stage notes by 22 Dec 12:20, stages 309 and 311 included.
  In particular:
  - R1 stops at 16,000 / 10,000 / 12,000 steps (seeds 42 / 1 / 2). In stage 311's split the 2 mm codes predict .881 of it,
    its own part is .031 (.016 when read from the other scan type) and .088 changes from run to run.
  - P512, the 2 mm model trained to rebuild in the contrastive pipeline: its held-out rebuild loss is lowest at 8,000
    steps (.290 to .293) and rises after. The autoencoder trained its own way reaches .266 at 2 mm.
  - The 64-unit 1 mm autoencoder's (stage 180): .3143 / .3156 / .3069.

#### Runs (twelve; 1 mm scans; seeds 42, 1 and 2; one GPU each)

Every run is stage 276's R1 job with **one change**. R1: the scan alone; four stride-2 convolutions and a fifth, flatten,
one linear map, one network per scan type; the contrastive loss (match a person's T1 to their own FLAIR); each scan moved on
its own by up to 3 mm and 3 degrees; batches of 32 people who look alike in the run's own code; AdamW at 1e-4; 20,000 steps;
a checkpoint every 2,000.

| name | the one change |
|---|---|
| **P1**, the matching autoencoder | the loss: each scan's code must rebuild that scan (unmoved). This needs a decoder: stage 157's 1 mm one |
| **R256, R128, R64** | the width of the code |
| **R1** (reused: stage 276's runs, stage 290's exports) | none: 512 units |

- **Which step is read.** Contrastive: stage 267's rule, the checkpoint with the lowest held-out loss on the 275 validation
  people, the earlier on a tie. P1: the same rule on its own held-out rebuild loss.
- **P1 is read a second time** at R1's step for the same seed, so that not even the step differs.

#### The split, with the fair cut

Stage 311's split, reader, shares, medians and intervals, with one change: what other models hold is taken out **from both
of their scan types**. For one code (say R1, seed 42, T1) the partners are always the other two seeds:

1. **coarse:** what the 2 mm codes predict (R_stop and ae512, the best contrastive and autoencoder codes; T1 and FLAIR);
2. **other loss:** what the other loss's 1 mm codes add (T1 and FLAIR), then a second look at all of these together;
3. **only:** what the same model's own seeds add, same scan type. This is fine detail that this loss keeps and the other
   does not;
4. **from the other scan:** what the same model's own seeds add when read from the other scan type instead (the same
   remainder as in step 3).

#### Rules (512 units, R1 against P1, unless a rule says otherwise)

- **f** is what "only" reads when there is nothing to find (stage 311's definition, from a simulation at these sizes).
  **L** is the larger of .02 and f. Both are written here before the scoring job is submitted.
- **Rule 1: does the contrastive loss, by itself, keep fine detail that rebuilding drops?**
  - **Yes:** R1's "only" is at least L, its interval's lower end is above f, and it is the loss, not the run (after one P1
    seed, another R1 seed adds more than after one R1 seed; that interval is above 0).
  - **A trace:** the same, but "only" is below L. **No:** its interval reaches f or below.
  - **Not more than another run would miss:** the size is there, the control fails.
  - **Depends on the step:** P1's two readings give different words.
  - The same is read for P1 (its mirror).
- **Rule 2: which loss keeps more of its own?** D = R1's "only" minus P1's. **Contrastive:** D ≥ .01, interval above 0.
  **Rebuilding:** D ≤ −.01, interval below 0. **About the same:** |D| < .01. **Unresolved:** anything else.
- **Rule 3: do both scans show it?** Read if rule 1 says yes or a trace. o = "from the other scan" divided by "only".
  **Both scans:** o ≥ .5, lower end above .25. **One scan type:** o ≤ .25, upper end below .5. **Partly:** anything else.
- **Rule 4: does a narrower contrastive code keep R1's own fine detail?** Read if rule 1 says yes or a trace, for 256, 128
  and 64 units. R1's remainder after steps 1 and 2 is predicted from the narrower code's other two seeds, same scan type.
  κ is that share divided by R1's "only". **Keeps it:** κ ≥ .75, lower end above .5. **Loses it:** κ ≤ .25, upper end below
  .5. **Keeps part:** anything else.

| Rule 1 | Rule 3 | What it would mean for the paper |
|---|---|---|
| yes | both scans | On real scans and with no labels, the contrastive loss by itself keeps shared fine content that rebuilding drops. This is what the theory says. |
| yes | one scan type, or partly | The loss changes what is kept, but the extra is not mainly shared content. |
| a trace | any | Real, but too small to build on. |
| no | – | The extra at 1 mm came from the set-up, not from the loss. The paper does not credit the loss. |

No result here says that the extra is anatomy, that it matters for a treatment effect, or that it is a discovery.

#### Described, no rule

- Each narrower code's own split, and R64 against the 64-unit autoencoder of stage 180 (its set-up still differs).
- Stage 309's gap for R1 against P1, the same number it read at 2 mm (+.077 and +.090).
- The usual reads for every model: FreeSurfer anatomy and lesion load, from one scan and from both; memorising; the held-out
  losses by width.
- Where R1's and P1's own fine detail shows (stage 311's maps), and whether these codes hold stage 311's white-matter grain.

#### Gates

- **C, the trainer copy.** P1 needs a copy of stage 276's trainer with two repairs: a restarted run must get its decoder
  back, and the two scan types go through the network one after the other, to fit the card. With both off it must train
  exactly as stage 276's copy. With both on: the same numbers as without them, and an interrupted run must continue as if
  nothing had happened. All checked on made-up scans before P1 is submitted. The contrastive runs use stage 276's copy
  itself.
- **T, trained.** P1: its training loss at step 20,000 is at most half its value at step 50, and its held-out loss at its
  stop is at most .364. That is .05 above the 64-unit autoencoder's median (.3143), twice the gap between P512 and ae512 at
  2 mm. If it fails, rules 1 to 3 are not read. Contrastive: the training loss at 20,000 is at most half its value at
  step 50. Each model needs at least two seeds.
- **I:** every export holds the same 1,121 and 431 people in the same order, at the step named.
- **N, the simulation, before the scoring job:** f and L are written here; a planted .05 is found in at least 80% of draws at
  every noise level; and rule 3's words are right when the planted detail sits in both scans and when it sits in one.
- **S:** no subject ID in anything copied back.

#### Other explanations, named before the results

1. **P1 rebuilt badly.** It sees moved scans and must rebuild unmoved ones, like P512. Gate T guards against a failure, not
   against a weaker model.
2. **Held, but faintly.** "Only" can mean that the other loss keeps much less of it (stage 311's simulation).
3. **The day of the scan.** T1 and FLAIR share that day's movement and noise. "Both scans" is not yet "anatomy".
4. **Memorising.** R1 memorises its training people. Every rule is read on new people.
5. **Width changes the reading.** A 64-unit code is less diluted for the reader than a 512-unit one, so κ can be above 1.

#### Expectation (before any result; low confidence)

- Rule 1: a trace, or a small yes (R1's "only" about .02, range .01 to .03). P1's below .01. Rule 2: contrastive or about
  the same.
- Rule 3: partly. The fair cut should take out some of the half that both scans showed in stage 311.
- Rule 4: 256 keeps it, 128 and 64 keep part.

#### What this stage does not do

- It trains no autoencoder at 256, 128 or 64 units. So at those widths the loss alone is not tested.

---

#### Record (written after the rules above; the rules are unchanged)

- **Submitted 22 Dec 12:26:** the nine contrastive width runs, `burden-s313-r{256,128,64}-s{42,1,2}`, on V100s (the kind of
  card R1 had). `job_width.sh`; stage 276's trainer and export, unchanged. The submit script compared the flags with the
  first line of R1's own log: only the width differs. All nine started at once, at about 1.15 s a step (about 6.5 hours).
- **Gate C passes** (12:31, `check_copy313.txt`), on made-up scans, on the CPU:
  - both repairs off: the same weights and losses as stage 276's copy, to the last bit, with and without `--recon-only`;
  - one scan type at a time: the same as both together, to the last bit;
  - a run stopped at step 4 and continued: the same as one never stopped, decoders included. Stage 276's copy fails this
    test (it goes on with new, untrained decoders), so a restarted P1 run would have been spoiled.
  - Memory: 1.8 GiB + .49 GiB a person in the batch, so about 19 GiB at 32 (both together: about 30).
- **Submitted 12:32:** P1, `burden-s313-p1-s{42,1,2}`. Seed 1 started at once on a V100: 2.0 s a step (about 11 hours).
  Seeds 42 and 2 found every card taken, so at 12:35, before they had started, they were queued again with the A100s
  allowed too (`requeue_rebuild.sh`). If one runs on an A100, that is a small difference from its R1 twin. Stage 222 trained
  one recipe on both kinds of card and read the same held-out anatomy within .003.
- **Run:ai's list calls these jobs "Failed" while their pods run.** The label is wrong. `status313.sh` reads the training
  logs instead.
- **The scorer** (`score/`): `split313.py` (the fair cut), `score313.py`, `test_score313.py` (10 tests), `job_score.sh`. It
  sits in its own folder because older modules would otherwise import this stage's `warm.py`.
- **Three checks added while coding, before any result:** the same job must repeat stage 311's .0398, stage 290's
  memorising of R1 and stage 304's lesion load of R_stop (.544 from one scan, .645 from both), each within .002.
- **Added to the described part while coding, before any result:** what scanner settings, sharpness and FreeSurfer's table
  predict of R1's and P1's own parts (stage 311's function).
- **Gate N passes: f = 0.0004, L = 0.0200** (12:53; `score/sim313.py`, `sim.json`, `sim_summary.json`, `sim.log`: 168 made-up
  data sets with the real numbers of people and units).
  - Nothing planted: "only" reads .0001 to .0004.
  - A planted .05 is found in every draw (it reads .036 to .039), and rule 3's words are right in every draw.
  - **Stage 311's cut is not safe.** In every made-up data set, .05 of R1's T1 code is also held by P1, but only in P1's
    FLAIR code. Stage 311's cut counts that as missing from P1: it reads .040 to .044 with nothing planted. The fair cut
    reads .0001 to .0004 on the same data. So stage 311's .040 and .031 may be partly or wholly this.
  - **A limit of the fair cut.** It misses small things. A planted .03 reads .001 to .021, and a planted .02 reads almost
    nothing (.0003 to .0005). So "no" means "nothing as large as about .05 of the code", and any number read here is too
    small rather than too large.
- **Added to the described part, 12:56, before any result:** stage 311's three pairs again, with the fair cut (the main
  contrastive code against stage 180's autoencoder, its mirror, and R1 against stage 180's autoencoder). This is the check
  that was offered to the user after stage 311. It has no rule.

#### Gate P (added 22 Dec 13:02, before any result): would the test have seen it in the other code?

- **Why.** Rule 1 can be fooled. When the reader cannot find what the other code does hold, it counts it as "only". The
  trial of the scoring job showed this (300 made-up people), and so does a simulation at the real sizes
  (`score/sim_gate_p.py`): nothing planted, but P1's codes are three parts noise to one part content. There "only" reads .016
  to .052, which rule 1 would call a trace or a yes. Rule 1's control does not catch it. An autoencoder's code may well be
  noisy, so this has to be checked on the real codes.
- **The gate.** R1's own part is put into P1's real codes (the other two seeds, same scan type, turned at random), as strong as
  it is in R1's code, and at 1/2, 1/4 and 1/8 of that variance. "Only" is read again each time. A copy counts as seen if at
  most half of "only" is left, for it and for every stronger copy.
  - A full-strength copy is not seen: rule 1's "yes" or "a trace" becomes **cannot tell**, and rules 2, 3 and 4 are not read.
  - The faintest copy seen is 1 or 1/2: the autoencoder **holds it more faintly, or drops it**.
  - It is 1/4 or 1/8: the autoencoder **drops it, or holds it at less than a quarter of the strength**.
  - The table above may say "drops" only in this last case. The mirror is read the same way.
- **Checked on made-up codes** (12 draws at the real sizes). Detail planted in R1 alone: copies down to 1/8 are seen at the two
  lower noise levels, down to 1/2 at the highest. The six draws that fool rule 1: "cannot tell" three times, "holds it more
  faintly, or drops it" three times, which is the truth there. Never "drops it".
- Stage 311 had no such gate. So it is also read for stage 311's pairs in the described part.
- **Rule 4's "loses it"** has the same limit: it means that the reader does not find it in the narrower code.
- **Added to the described part, 13:05, before any result:** the FreeSurfer and lesion reads are also done on the averaged code
  (stage 314, finished today at 12:49: a contrastive code reads better when its T1 and FLAIR codes are averaged than side by
  side). Without it, "both scans" would sell the contrastive codes short.

#### Running (22 Dec 13:06)

- P1 seeds 42 and 2 found a card at 13:00, so all twelve runs train. Expected ends: the nine width runs about 19:15, P1 seed 1
  about midnight, P1 seeds 42 and 2 about 01:00 on 23 Dec.
- `wait_s313.sh` watches from the PC (`wait.log`, `wait.pid`). When all twelve are done it submits **one** CPU scoring job,
  copies back the group results and writes `score/rules.txt`. If Run:ai's login has expired by then, it says so in `wait.log`
  and keeps trying. Only the user can renew it.
- The scoring job was tried whole on the PC with made-up codes and scans of 440 people (`score/trial_score.sh`). The trial
  found two faults before any real result: the grain was read with a wrong array shape, and rule 1 could be fooled (gate P).

#### The floor for stage 311's pairs (added 22 Dec 13:49, before any result; `score/sim_pairs.py`, 96 full-size draws)

f = 0.0004 was found with 512 units on both sides. Stage 311's pairs hold 64-unit codes, and a narrow, noisy code hides some of what it
holds from the reader. With **nothing planted**, the fair cut then reads (95th percentile of 12 draws):

| Changes from run to run (share of the code) | .20 | .39 | .53 |
|---|---|---|---|
| C1 against A1, all codes 64 units | .0002 | .0006 | .0166 |
| R1 against A1, 512 against 64 units | .0002 | .0005 | .0270 |

- **Which column applies?** On the real codes stage 311 read a run-to-run part of .36 for C1 and .09 for R1, so the first two: a floor below .001.
  The floor then does not explain stage 311's .040 and .031. What its same-scan cut added is what the fair cut will show.
- At every noise level the same artefact reads at most .0006 from the other scan type. For these pairs (described, no rule) the part read from
  the other scan type is therefore the safest number to quote.
- Rules 1 to 4 are unchanged: R1 and P1 have 512 units each.

**Two runs were moved (22 Dec, 13:37):** the scheduler made room for stage 315's nine runs by moving R256 seed 42 and R128 seed 1. Both went on from
their step-2,000 checkpoint, about half an hour behind. The scoring waits for P1 in any case.

**The cluster may take places back (written 22 Dec 14:04, before any result).** The project's share is 1 GPU; it holds 22. Any run can be moved at any time, and
a moved run goes back to its last checkpoint (2,000 steps: about 67 minutes for an autoencoder, 38 for a contrastive run). So every time given here may slip.

- So the scoring job may now be started again by the cluster: a finished part is marked and not done again; a real failure still stops for good.
  Only `job_score.sh` and `submit_score.sh` changed; no score code, rule or threshold did. Tested part by part (finished, failed, killed); the dry run passes.
- `wait_s313.sh` was started again at 14:03 (the earlier log is `wait_before_1405.log`): it now also calls out if the scoring takes more than an hour and a half.

---

#### Result (scoring job `burden-s313-score`, submitted 23 Dec 00:25, read 00:37; recorded 23 Dec by session 0cb0e764; `score/rules.txt`, `score/score.json`)

All gates pass, and the job repeats the numbers of stages 311, 290 and 304.

- **Rule 1: cannot tell, for either loss.**
  - Only the contrastive runs share .037 [.036, .039] of R1's code. Only the autoencoder's runs share .022 [.021, .023] of P1's code (.068 at R1's
    step). By size and control both would have read "yes".
  - **But gate P fails for both.** A copy of the same part, put into the other loss's code as strong as the original, is missed completely: 1.00 of
    "only" is left at every strength. So the other loss may hold this detail just as strongly.
- **Rules 2, 3 and 4 are not read**, because gate P fails.
- **Stage 311's pairs, with the fair cut:** the main contrastive code against stage 180's autoencoder .032 [.030, .034] (was .040), its mirror .009 (was
  .003), R1 against stage 180's autoencoder .037 [.036, .039] (was .031). Gate P fails for the first and the last (the mirror has no gate P). So
  **stage 311's "yes, a little" is withdrawn:** it is not shown that the 1 mm autoencoder lacks this detail.

**Why the gate fails (looked at after the result).**

- Once the 2 mm codes are taken out, the reader picks its heaviest penalty for the other loss's code in all 72 fits (and in all 78 of stage 315). That
  means it predicts nothing from that code.
- The program is not broken. The same steps do take out R1's own part when the partner is another R1 run (a further run then adds .000).
- In the made-up codes of gate P the same step found something in every draw (.02 to .08). So the real codes are harder to read than my
  simulation was, and passing the simulation did not protect this test.
- Probably (not tested) the copy is lost because it is a few percent of the other code, underneath the much larger content that the 2 mm codes already explain.
- **A test that could tell** would take the 2 mm codes out of both sides first, and then read one remainder from the other. It is not written and not run.
  It needs the user's word.

**The usual reads (described here; stage 315's rule 2 judges them).** With only the loss changed, R1 reads more of the brain than P1 in every way of reading:
the 192 measures .303 against .230 from one scan, .302 against .262 side by side, .324 against .259 averaged.

**Against my expectation.** I expected a trace or a small yes for R1 and less than .01 for P1. Both read larger, and neither counts.

**Do not quote** .037, .022, .040 or .031 as detail that one loss keeps and the other drops.
