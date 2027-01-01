# Stage 326: do 16 brain regions, fixed in advance, give back features that the whole-brain code loses?

Rules written 23 Dec 2026, 09:33 GMT (desktop session ba02715e). The user: "Write the rules", answering "Shall I write
the rules for testing the 16 fixed brain regions on both the faint spot and sulcal width at 40% strength?"
**Rules only at first; the user's "Run it all" followed at 09:41** (what was started: last section).

## Why

- The story for the paper: whole-brain training loses some features, that biases causal estimates, and training region
  by region gives the features back.
- Stage 302 showed the last part once, for a faint spot, with **a region placed on the spot**. A real method does not
  know where the lost feature is. So here the regions are fixed beforehand, without knowing where any feature is.
- One small spot is a narrow case. So there is a second lost feature of another kind: sulcal width, made faint. It
  changes the whole brain a little instead of one place a lot.

## Terms

- **The spot:** stage 302's faint spot in the white matter, about 125 of the scan's 262,144 voxels. Its size follows
  brain size (0.6) and a part of its own (0.8).
- **Sulcal width at 40%:** the factor's effect on the scans is multiplied by 0.4 (stage 295).
- **Regions:** stage 151's 16 regions, about 5,000 voxels each, made on 7 Dec from voxel positions alone.
- **E's network:** the study's best network so far (stage 277): four convolution layers, then one linear layer. Every run
  here uses it, with its training settings unchanged.
- **Whole-brain code:** the output of one network that sees the whole brain.
- **Regional code:** 16 networks, one a region, each seeing its region alone; their outputs side by side.
- **Look-alike batches:** a person is trained beside the 31 people with the most similar codes (the study's usual
  way). **Random batches:** beside 31 people drawn at random.
- **Own part:** the part of a factor that no other factor causes.
- **Held:** the own part is read from the code with R² of at least .40, from T1 and from FLAIR (1,000 test people).
- **Seed:** the starting number of one training run. Codes of different seeds are separate tries.

## What was checked before these rules (no training; `sizing/`)

1. **The scans show both features** (a reader that is given the labels, lower of T1 and FLAIR). The spot: .74 in
   region g01, .77 in g09, nothing in the other 14. Sulcal width at 40%: .48–.66 in 15 regions, nothing in g09;
   whole brain .74.
2. **The regions fall badly for the spot.** The border between g01 and g09 cuts it in two (47% and 53% of its effect),
   and nobody's spot lies in one region. A ball of about its size (179 voxels) is cut less than here at 91% of the
   places in the brain. So this is a hard case for fixed regions, not a favourable one.
3. **Untrained networks hold neither feature.** Untrained regional codes read .16 for sulcal width at 40% (highest .19)
   and −.01 for the spot; one untrained whole-brain network of the same width (128 units) .23 (highest .24) and −.01.
   At full strength they read .50–.55 for sulcal width, over the bar, so the full-strength scans could not be used.
4. **What each loss costs.** In a treatment-effect estimate (true effect 1) leaving out the spot adds a bias of .06,
   sulcal width .06, both .13.
5. **A code as wide as 16 regions can still repair the estimate.** With codes from earlier stages that hold the
   feature, the joined code removes .036 of the .062 for the spot (one region alone .042) and .059 of the .085 for
   sulcal width. With its people shuffled it removes nothing (≤ .005).
6. **One set of scans can carry both features.** With the sulci at 40% the spot still fits, at the same three voxels,
   in all 324 people tried, and nobody's values change.
7. **The reader.** Joined codes need a reader with one kernel per network (stage 300). All codes here are read with
   it, and it picks its settings for each factor. Stage 302's reader picks one setting for all factors together, which
   reads weak factors a little lower. So stage 302's four arms count 0, 0, 0 and 8 of 10 here, against 0, 0, 0 and 7
   there (one code: .42 against .34). Stage 295's loss of sulcal width at 40% stands: 0 of 10, highest .11.
8. **Not known: whether our best network loses sulcal width at 40%.** Stage 295 showed the loss with the paper's older
   network. E's network was never trained on faint sulcal width. Hence the pilot.

## Steps

**Changed on 23 Dec, 12:05, before any run of the test: 50,000 steps instead of 20,000, two readings, a longer pilot. See "The training length changed" at the end.**

**1. Pilot** (this PC, 5 runs). E's network, whole brain, 10 units, look-alike batches, seeds 16–20, on stage 295's
   scans with sulcal width at 40%.
   - At most 1 of 5 holds it: 40% stays.
   - Otherwise the same pilot at 20%, then at 10% (both sets of scans exist).
   - Held by 2 or more even at 10%: the best network does not lose faint sulcal width, which is a finding. The stage
     then tests the spot alone, on stage 302's scans.

**2. One new set of scans** with both features, everything else as before.

**3. The test: three kinds of code, two kinds of batches** (E's network, 20,000 steps):

| code | networks × units | look-alike batches | random batches | runs |
|---|---|---|---|---|
| whole brain | 1 × 11 | 10 codes | 10 codes | 20 |
| whole brain, as wide as the regions | 1 × 128 | 5 codes | 5 codes | 10 |
| **regions** | 16 × 8 | 5 codes | 5 codes | 160 |

- Seeds 6–15 for the first row, 6–10 for the others.
- Both kinds of batches from the start, because what is known pulls both ways. A region learned the spot only with
  random batches (7 of 10 against 0). At full strength sulcal width was held more often with look-alike batches (9 of
  10 against 1).

## Rules, for each feature on its own

**Changed on 23 Dec, 12:05, before any run of the test: 50,000 steps instead of 20,000, two readings, a longer pilot. See "The training length changed" at the end.**

**Rule 1. Is it lost?** Lost: at most 2 of the 10 whole-brain codes hold it, with each kind of batches. A feature that is
not lost gets no verdict from rules 2–4.

**Rule 2. Do the regions give it back?**
- **Given back:** at least 4 of 5 regional codes hold it, with either kind of batches.
- **Not given back:** at most 1 of 5, with both kinds.
- **Otherwise** five more seeds of the better kind, once, on the user's word (for the spot only g01 and g09, 10 runs; the
  other regions cannot show it. For sulcal width all 16, 80 runs). Of the ten: at least 8 given back, at most 2 not
  given back, 3–7 **given back in some seeds**.

**Rule 3, for a feature given back. Is it the regions, or only the number of units?** The wide whole-brain code (128
units), read with one kernel and with one kernel per 8 units; the better reading counts.
- At most 1 of 5 hold it, with both kinds of batches: **it is the regions.**
- At least 4 of 5 with either kind: **the units do it, not the regions.**
- Otherwise: not settled.

**Rule 4, for a feature given back. Does it matter for a causal estimate?** Stage 302's rule R3 unchanged, with five
seeds: the bias of a treatment-effect estimate with the whole-brain code alone (look-alike batches), against the same
code with the regional code beside it. **Repaired:** the regional code removes at least .02 of the bias this feature
causes, with the 95% interval above zero, in T1 and in FLAIR. Its control: the regional code with its people shuffled must
change nothing (within ±.02), or the rule is not read.

## What the answers would mean

| the spot | sulcal width | what the paper can say |
|---|---|---|
| given back | given back | Regions fixed in advance give back faint features, small or widespread. The general story stands. |
| given back | not | Regions give back small features in one place. Faint widespread ones stay lost, and the paper says so. |
| not | given back | Regions help with widespread features. A small one needs a region placed on it (stage 302). |
| not | not | Fixed regions do not give lost features back. Only a region placed on the feature is shown to help. |

- "Given back" counts here only if rule 3 says it is the regions.
- A feature given back only in some seeds, or left unsettled by rule 3, is reported as just that. It fills no row.
- If the two features need different kinds of batches, the sentence adds: "when each region is trained with both kinds".

## Gates (if one fails, what it covers is not read)

- **Scans.** The same people and values as the main scans. Outside the spot, every voxel equals stage 295's scans with the
  same sulcal width. The label reader finds the spot at .60 or more in g01 and in g09, and sulcal width at .40 or
  more in at least 12 regions.
- **Regions.** Each region's scans equal the full ones inside the region and are zero outside.
- **Runs.** The frozen trainer (`warm.py`, cee2a4d38d02), the right arguments, 20,000 steps. A run that is stopped or
  moved starts again from step 0 and is never continued.
- **Training worked.** The contrastive loss ends at .60 of its step-50 value or lower in every run (first written as half;
  see "Filled in"), and at least 4 of 5 regional codes of a kind hold brain size's own part. A kind that fails is "not
  trained" and takes no part.
- **Untrained codes.** The untrained copy of every regional and wide code reads below .40 for the feature.
- **The reader** (`read326.py`) gives today's reads again for stage 302's 40 codes (`sizing/known_*.txt`: 0, 0, 0 and 8 of
  10).
- **The estimate.** Stage 298's check passes with the true factors for each lost feature.

## Filled in on 23 Dec, 09:52 GMT, before any run of the test existed

- **The loss gate's bar is .60, not half.** Stage 300's single-region runs, all of them good, ended at .30–.49 of their
  step-50 loss. With 160 runs one of them would pass .50 by chance and strike out a whole kind of batches. A network that stops
  learning stays above .65 (the loss is at about .70 of its start by step 200).
- **Rule 3, "the better reading counts":** for each wide code, the higher of its two readings.
- **Rule 4 uses the kind of batches whose regional codes hold the feature in more seeds;** a tie goes to look-alike batches, as
  in stage 302. Each network's code is first divided by one number, its own spread, as in the check before the rules
  (`power326.py`, "all").

## Described, no verdict

- **All eight factors at once:** in how many seeds the whole-brain and regional codes together hold every own part,
  against the whole-brain code alone. Also the bias when both lost features confound (about .13 if both are lost).
- Which regions hold each feature, each region read alone.
- The regional codes of both kinds of batches side by side.
- Ten whole-brain networks side by side: does training many networks do what the regions do?

## Chance (`chance326.py`, exact)

- If regions made no difference, a feature would be called lost and then given back in under 1% of cases, whatever
  its true rate.
- If the better kind of batches truly holds the feature in 90% of regional codes, it is called given back in 96% of
  cases; 80% → 80%; 70% → 58%; 50% → 20%.
- A true rate of 10% in whole-brain codes passes as lost in 86%, 20% in 46%, 30% in 15%.

## Plain explanations to keep in view

- **More units** or **more networks:** the wide code (rule 3); ten whole-brain networks side by side (described).
- **Many random numbers read a widespread feature without training:** true at full strength (.50), not at 40% (.16).
- **The batches, not the regions:** both kinds are run for every kind of code.
- **A sixteenth of the brain holds a sixteenth of a widespread feature.** Every region shows sulcal width about equally
  (at most 9% of its effect in one region), beside everything else that region shows. So a region need not find it any
  easier than the whole brain does. This is the reason to expect the second row of the table.

## Expectation (mine, before any result; low confidence)

- The best network also loses sulcal width at 40%: 70%. It loses the spot again: 90%.
- The spot is given back: 50%, with random batches. In stage 302 the region with the whole spot learned it in 7 of 10;
  here two regions see half each.
- Sulcal width is given back: 35%, with look-alike batches if at all.
- So, if both are lost: both given back about 1 in 6, the spot alone or neither about 1 in 3 each, sulcal width alone
  about 1 in 6.
- The wide code holds either: 10%. The estimate is repaired once a feature is given back: 70%.

## What this stage does not cover

- Real scans: nobody knows there which feature is lost. Only two features, each at one strength.
- Only one set of regions. If the spot is not given back, the border through it is the first suspect. Stage 151's other
  set (32 smaller regions, also from positions alone) holds the whole spot in one region: a next test, not part of this
  one.

## Cost (each step needs the user's word)

- **This PC:** the pilot takes about 2 hours on the graphics card. Meanwhile the scans are built (25 minutes, 3.4 GB on
  `/data`) and cut into 16 regions. Then the 30 whole-brain runs, about 11 hours.
- **Run:ai:** the 160 region runs, one a job (one V100, 8 cores, about 1.5 hours each). Stage 300's 70 such jobs
  took 6 hours, so about 14 hours if the cluster is as free as then. The regions' scans take 54 GB there.
- Reading: about half an hour. Everything uses simulated scans only.

## Files

- `size326.py`, `sizing/regions.txt` — what each region shows of each factor (label reader).
- `place326.py`, `sizing/place.txt` — how fixed regions cut a small feature, here and anywhere in the brain.
- `floor326.py`, `wide326.py`, `sizing/untrained_*` — the untrained codes and their reads.
- `power326.py`, `both326.py`, `sizing/power_*.txt`, `sizing/both.txt` — the estimate: cost of a loss, wide codes.
- `room326.py`, `sizing/room.txt` — the spot's room when the sulci are at 40%.
- `read326.py`, `test326.py` — the reader and its tests (equal to stage 300's reader; the graphics-card version equal to
  the slow one). `known326.py`, `known295.py`, `sizing/known_*.txt` — known codes read with it.
- `chance326.py`, `chance.txt` — the exact chances; `chancelong326.py`, `chancelong.txt` — with two lengths. `design326.py`, `design326.png` — a picture of the design.
- `build326.py`, `gates326.py`, `mask326.py`, `test_scans326.py` — the new scans, their gate, the 16 regions, the tests.
  `check_scans326.sh`, `banks326.sh` — run them and copy to the cluster. `gates/s326a40/` — the results; `banks/` — each region's manifest.
- **The pilot at 40% (20,000 steps):** `run326.sh`, `pilot326.sh`, `bundle326.sh`, `score326.py`; the early look `course326.py`, `course/`.
- **The runs of 50,000 steps** (since 23 Dec, 12:05): `long326.sh` (this PC: the long pilot, the test's 30 runs), `pilotlong326.sh` (reads the
  long pilot at step 20,000 and at its end), `startpilot326.sh` (starts it only if the pilot before says so), `codes326.py` (a run's codes at several steps), `go326.sh` (starts the test once the pilot allows
  it): `job326.sh`, `submit326.sh` (Run:ai), `wait326.sh` (watches, copies back, reads). The last four were rewritten for this length before
  any use.
- **The read:** `rules326.py`, `scorelong326.py`, `effect326.py`, `score326.sh`. Its tests: `test_rules326.py`, `test_effect326.py`,
  `test_livelong326.py` with the stand-in codes of `mocklong326.py` (for 20,000 steps: `test_live326.py`, `mock326.py`). Results:
  `pilot/40/read.txt`, `pilot/20/early.txt`, `pilot/20/read.txt`, then `run/read.txt`.
- On `/data/natalia/synthetic_banks/stage326/`: the scans, the 16 region copies (about 17 GB in all) and the networks.

## Started (23 Dec; the user, 09:41: "Run it all")

- **What that covers:** the pilot, the new scans and the 30 whole-brain runs on this PC; the 160 region runs on Run:ai if the pilot
  shows the loss. Not covered: rule 2's extra seeds, removing anything, a commit.
- **Pilot:** `run326.sh pilot 40`, started 09:44, five runs side by side (log `logs/run_pilot.log`). The graphics card is shared with
  another session's three long runs (stage 321), so a step takes about .8 s instead of .35: about 4.5 hours instead of 2.
- **The new scans:** `bank_causal_nofield_fixedpos_s326a40` (on `/data`, linked here), built 09:46–09:59 by `build326.py`.
  **The gate passes** (`gates/s326a40/gates.txt`, 10:03): same people; against stage 295's scans at 40% no voxel differs outside the
  spot's cube, in any of 3,400 people and both views; the label reader finds the spot at .75 (g01) and .77 (g09), and sulcal width
  at .40 or more in 15 of 16 regions.
- **The gate on the estimate passes for both features** (`gates/s326a40/estimate.txt`, 10:23; true factors only, 100 tasks): leaving
  out the spot adds .067 of bias, sulcal width .059; with all eight true factors the bias is −.007.
- **The scoring was written before any run of the test existed:** `rules326.py` (the rules as functions; every branch tested),
  `score326.py` (the reads and gates), `effect326.py` (rule 4; it returns stage 302's stored fits exactly).
- **Rehearsed on stand-in codes** (`mock326.py`: earlier stages' real codes under this stage's names, 10:21). It gave the known answers:
  the spot lost by both kinds of whole-brain code, given back by the "random" regions only, "it is the regions"; sulcal width, at full
  strength there, "not lost" and so without a verdict. One thing learned: the spot reads higher in 16 regions side by side (.59–.71)
  than in its own region alone (.30–.68), because the other regions tell brain size apart from it.
- **The live gates were tested** (`test_live326.py`, 10:53) on 190 finished runs of stages 286, 300 and 302 under this stage's names:
  all six pass, and each of six planted faults is found by its own gate (a loss that stays high, another number of neighbours, another
  region's scans, a run that did not end, an unchecked region, a reader that reads otherwise). Stage 300's region runs ended at
  .30–.49 of their step-50 loss with look-alike batches (75 runs) and at .18–.20 with random ones (5), so the bar of
  .60 leaves room.
- **All 16 regions are cut and pass their gate** (10:49): equal to the full scans inside, zero outside. All are on the cluster with
  equal checksums (11:01; `logs/banks_s326a40.log`).
- **The submission's dry run passes** (11:03): 160 commands with 160 names (`run/submit_s326a40.txt`), one V100 and 8 cores each. Its
  first try found that the folder for this list was missing; now made by the script.
- **The scans also lie on this PC's fast disk** (11:04; 17 files, equal to the original and to the cluster's copy), because five runs
  reading at once from the slow `/data` disk would wait for it. `go326.sh` points the link there. It is in this session's scratch
  folder: if that is ever cleared, point the link back to `/data/natalia/synthetic_banks/stage326/`.
- **The cluster job was rehearsed** in a scratch copy of the cluster's folders (60 steps): it puts a half-finished run aside, trains from
  step 0, writes both codes and its done mark, and does not run twice. The watcher's copy step was tested on 800 small files: it finds a
  missing and an altered one.
- **Side jobs slowed the pilot for a few minutes** (10:11–10:15, 2 s a step): the PC's memory was full. Nothing heavy runs beside it now.

## A warning about the training length, and an early look at the pilot (23 Dec, 11:50–12:01; no rule changed, nothing submitted)

- **The warning** came from stage 316's session (the user had told it to warn this one): region networks with look-alike batches are
  still learning at 20,000 steps and are level only at about 50,000. Checked at its source (`causal/stage316/NOTES.md`, `run/check.txt`):
  right. It touches the 80 look-alike region runs planned here, and stage 302's 0 of 10 for the look-alike region.
- **It touches the word "lost" too.** No kind of run has a level loss by step 20,000. Median training loss at steps 14,000 and 20,000: whole
  brain .72 and .51 with look-alike batches, .30 and .22 with random ones; single regions 5.25 and 4.50; the region placed on the spot 4.77
  and 3.80, with random batches 1.19 and .97.
- **What is known about later steps.** In stage 302 the spot reads about 0 at every kept step up to 20,000, in all 20 whole-brain codes and in
  the ten look-alike region codes. The region with random batches learns it from step 4,000 on and is level by about 16,000. No whole-brain
  run of E's network on these scans has trained for longer than 20,000 steps.
- **More steps are not simply better.** With random batches the whole-brain codes' linear reads fall as they train (brain size .82 at step
  4,000, .13 at 20,000; the kernel reader still finds .87). So both lengths would have to be read.
- **An early look at the pilot, for this question only** (`course326.py`, `course/pilot40.json`; 11:55–11:59). At step 12,000 all five codes
  hold sulcal width at 40%: .61, .58, .47, .68, .61 (seed 16: .11 at step 4,000, .35 at 8,000). The pilot's rule is still read at step 20,000,
  as written, and no run was touched. If it stays so, 40% is too strong for E's network, the next pilot is at 20%, and no region job goes
  out at 40%.
- **So stage 295's loss at 40% (0 of 10) belongs to the older network.** How faint a feature must be to get lost depends on the network.
- **Proposed to the user, not decided.** (1) The short pilots go on as written, as a first screen. (2) At the strength where the short pilot
  shows the loss, a long one before the test: five whole-brain runs of 50,000 steps on new scans that hold both features. (3) The test at 50,000
  steps, every kind of code read at 20,000 and at 50,000 steps, the better length counting for each kind alike. That is about 600 GPU-hours
  on Run:ai instead of about 240, and about two days on this PC instead of one. The other choice: 20,000 steps as written; "lost" and "not given
  back" then hold for 20,000 steps only, and are written so.
- **Run:ai's login had expired** (seen 11:59); the user renewed it by 12:04.

## The training length changed (23 Dec, 12:05; the user: "Train longer"; before any run of the test and any run at 20% existed)

**Why.** Region networks with look-alike batches learn until about step 50,000 (stage 316), and no kind of run here has a level loss at 20,000. A
feature that a network has not learned *yet* must not be called lost, nor "not given back".

1. **Length.** Every run of the test trains for 50,000 steps. The learning rate is constant, so each run passes through the 20,000-step
   network that was first planned. The networks are kept every 2,000 steps; codes are written at steps 10,000 to 50,000, every 10,000.
2. **Two readings.** Each code is read at 20,000 and at 50,000 steps. For each feature and each kind of code (whole brain, wide, regions, each
   with look-alike or random batches) the length at which more codes hold the feature counts; a tie goes to 50,000. This holds for every kind
   alike, so the length favours no side. The numbers in rules 1 to 3 stay.
3. **Still climbing.** A low count is not read as "lost" (rule 1), "not given back" (rule 2) or "it is the regions" (rule 3) if the feature is on
   its way in those codes: their median read at step 50,000 is at least .05 above the one at 40,000. The word is then **still climbing at
   50,000 steps**, and the feature fills no row of the table.
4. **Rule 4** takes both codes, the whole-brain and the regional one, at the length that counts for the regional code.
5. **The pilot below 40%** is made of the test's own first kind of code, in one go instead of a short and a long one: five whole-brain runs, 11 units,
   look-alike batches, seeds 16–20, 50,000 steps, on new scans with both features and sulcal width at 20% (then, if needed, 10%).
   - At step 20,000: 2 or more of 5 hold sulcal width → too strong. The runs are stopped, and 10% follows.
   - At the end, at the better length: at most 1 of 5 holds it and it is not still climbing → this strength stays. Otherwise 10% follows.
   - Not lost even at 10%: E's network does not lose faint sulcal width, which is a finding. The test is then run for the spot alone, on the
     scans at 40%: they hold the same spot, and their 16 regions are already cut (before: stage 302's scans).
   - **The spot** is read from the same five codes. If 2 or more hold it at the better length, or it is still climbing, longer training
     teaches it to the whole-brain network, and stage 302's reading holds for 20,000 steps only. The region runs then wait for the user.
   - Random batches get no pilot. At 20,000 steps none of ten whole-brain codes trained with them showed the spot either.
6. **Trainer.** Stage 301's copy (`74919e5963e4`), on both machines. It trains as stage 267's does and saves its whole state every 1,000 steps, so a
   run that is stopped or moved goes on from there (before: from step 0 again). Stage 316 trained the same kind of runs with it.
7. **Gates** as before, but with 50,000 steps, this trainer, and the loss at step 50,000 (bar .60 as before).
8. **Not changed:** the kinds of code, the widths, the seeds, the bar of .40, the numbers in the rules, the answer table, the reader.
9. **Cost, as told to the user:** about 600 GPU-hours on Run:ai instead of about 240; about two days on this PC instead of one.
10. **Chance** (`chancelong326.py`, `chancelong.txt`, exact; 12:25). Counting the better of two lengths gives luck more tries. If regions made
   no difference, a feature would be called lost and then given back in at most 1.8% of cases, even if the two readings of a run were as
   good as two different runs (with one length .9%).

**Expectation (mine, before any run at 20%):** E's network misses sulcal width at 20% after 50,000 steps: 40%. If it does not: at 10%, 45%. It
still misses the spot after 50,000 steps: 80%.

## Prepared for 50,000 steps (23 Dec, 12:05–12:31)

- **The scans at 20%** (`bank_causal_nofield_fixedpos_s326a20`): built 12:05–12:19. **The gate passes** (`gates/s326a20/gates.txt`, 12:22): same
  people; against stage 295's scans at 20% no voxel differs outside the spot's cube; the label reader finds the spot at .75 (g01) and .77
  (g09), and sulcal width at .40 or more in 15 of 16 regions (whole scan .70). The 16 regions are cut only when the pilot allows the test.
  The scans lie on the fast disk too (scratch folder; 17 files, equal to the original on `/data`). The copy of the 40% scans there is deleted
  again, because that disk was 99% full; the original stays on `/data`.
- **The code writer** (`codes326.py`) returns stage 302's stored codes exactly, at step 20,000 and untrained (12:08).
- **This PC's runner was rehearsed** in a scratch copy of the study (12:14–12:20, 60 steps): a trainer that was stopped goes on from its last
  save, the codes of every step are written, the pilot's early and final reading find them, and a second start trains nothing twice.
- **The rules** with two lengths and "still climbing" are functions in `rules326.py`; every branch is tested, and without the new words they give
  the same answers as before in 62,208 combinations.
- **The submission's dry run passes** (12:17): the trainer, its restart helpers, the code writer and all files they import are the same on the
  cluster; 160 commands with 160 names; no job of this stage exists.
- **The cluster job was rehearsed** in a scratch copy of the cluster's folders (12:20–12:28, 60 steps): killed after a save it goes on from there,
  writes the codes of every step and its done mark, and does not run twice; a trainer that fails three times ends the job for good; scans
  with another manifest are refused.
- **The watcher was tested** on this PC with a stand-in cluster folder (12:23; 160 runs, 1,440 small files): it copies, compares every
  checksum and starts the reading; it stops on an altered copy, a missing file, a failed run, and when this PC's runs stop early.
- **The new read (`scorelong326.py`) was rehearsed on stand-in codes** (`mocklong326.py`, 12:22–12:30). It gave the known answers: the spot lost by
  every whole-brain code; given back by the "random" regions, though only their 50,000-step codes hold it, so that length counted; "it is the
  regions"; sulcal width, at full strength there, "not lost".
- **Its live gates were tested** (`test_livelong326.py`, 12:31) on 190 logs and reports of the same trainer copy (stage 316's, cut at step 50,000) under
  this stage's names. All six gates pass, and each of eight planted faults is found by its own gate (among them a run of 20,000 steps and
  a run by another trainer). Every branch of the long pilot's rule reads as written.
- **Next:** the pilot at 40% is read at about 13:35. If it says "too strong", `startpilot326.sh s326a20` starts the long pilot at 20%.

## The pilot at 40%: too strong (read 23 Dec, 14:03; `pilot/40/read.txt`)

- **All five codes hold sulcal width at 40%.** Its own part, T1 / FLAIR: .69 / .77, .72 / .79, .75 / .76, .76 / .81, .74 / .77 (untrained: −.01). The
  rule says "too strong", so the pilot is repeated at 20%.
- The gate passes: the right trainer and arguments, 20,000 steps, loss at the end .06–.07 of its step-50 value.
- The five codes hold everything else in those scans too. Median of the lower view: brain .99, ventricle .94, burden .67, thickness .87, temporal .96,
  left–right .96.
- **Beside stage 295** (the same scans, 10 units, 20,000 steps, but the older recipe: another network, a second input channel, a prediction term):
  0 of 10 codes, highest .11. So the loss at 40% belongs to that recipe, not to whole-brain training as such. Which of the three
  differences matters is not known.
- **For the paper:** with E's network the only shown loss is the spot, and that after 20,000 steps. Whether a second feature is lost is what the
  next pilot tests.
- My expectation (70%: also lost by the best network) was wrong.

## The long pilot at 20% (started 23 Dec, 14:04)

- `startpilot326.sh s326a20`: five whole-brain runs on this PC, seeds 16–20, 11 units, 50,000 steps (log `logs/long_pilot_a20.log`). Their recorded
  arguments differ only in the seed (checked 14:07).
- **Speed.** The runs took .84 s a step, not .6 as first noted: the PC is short of memory, and 80% of their time went into handing each batch's
  memory back and asking for it again. Two settings of the C library's memory allocator (`long326.sh`, `MALLOC_...`) let a run keep that memory. Building a batch then takes
  a ninth of the time and the batches are identical (16:41). At 16:45 the five runs were stopped and went on from their saves at step 11,000
  (`restart326.sh`). Since then .24–.30 s a step: step 20,000 at about 17:30, the end at about 20:00.
- `pilotlong326.sh s326a20 early` waits for step 20,000 and reads the first half of the rule (→ `pilot/20/early.txt`).
- **An early look at step 10,000** (`course326.py` → `course/pilot20.json`, about 16:00) only decides what is prepared meanwhile: the scans at 10%, or
  the 16 regions of the scans at 20%. The rule is read at step 20,000, as written.
- **What it showed** (16:32; the first try at 16:22 read nothing, because the command named no run; the script now refuses that). Lower view of each
  code's read, seeds 16–20:

  | own part of | step 4,000 | step 8,000 | step 10,000 |
  |---|---|---|---|
  | sulcal width (20%) | −.02 to −.01 | −.01 to .05 | .01 to .08 |
  | the spot | −.02 to .00 | −.01 to .00 | .00 |
  | burden | .05 to .34 | .53 to .64 | .63 to .67 |
  | thickness | .45 to .60 | .67 to .71 | .73 to .76 |

  Sulcal width may just be starting. In the pilot at 40% it was at .11 by step 4,000 and .35 by step 8,000 (seed 16). So the scans at 10% are
  prepared first (`build326.py --dose 0.1`, 16:48).
- **The start script was rehearsed as a whole** (`go326.sh`, 14:17–14:21) in a scratch copy of the study, with stand-ins for `ssh`, `scp` and `runai` that act on
  this PC only: its checks pass, the runner starts, 160 jobs with 160 names are sent, the watcher starts; a second start and a second
  submission are refused. One flaw found and fixed: it printed a "SUBMIT FAILED" line though nothing had failed.
- **The scoring script was rehearsed as a whole too** (`score326.sh`, 14:14–14:38), unchanged, in a scratch copy of the study with the stand-in codes and 190
  real logs under this stage's names: the tests, the reader's check on stage 302's 40 codes, the reads (five taken again: equal), all six gates, the
  rules and the estimate with its 100 simulated studies. It gave the known answers, with the estimate "repaired" for the spot, as in stage 302. The
  estimate slowed the pilot to about 1.1 s a step for 15 minutes; since then .6 again.

## The scans at 10%: their gate fails (23 Dec, 17:12; written before the long pilot at 20% was read at step 20,000)

- **Built** 16:48–17:04 (`logs/build_a10.log`), read by the label reader, then the gate (`gates/s326a10/gates.txt`). Stage 295's scans at 10% had been
  removed from this PC on 22 Dec, so the gate compared with a copy from the cluster (the six files' checksums equal those in
  `stage295/removed_a10.txt`).
- Same people: passes. Same scans outside the spot: passes. **Both are shown: fails.** The spot is there (.75 in g01, .77 in g09), but sulcal width
  reads .40 or more in only 6 of the 16 regions (bar 12). The regions read .32 to .53, g09 nothing. The whole scan still shows it: .65.
- **By the rules** ("if one fails, what it covers is not read") sulcal width gets no region test at 10%. So 20% is the lowest strength that can
  carry it.
- **What follows, fixed now:**
  1. The pilot at 20% says "the strength stays": nothing changes, the test starts at 20%.
  2. It says "too strong": the five whole-brain runs at 10% follow, as rule 5 says. They ask only whether E's network loses sulcal width at 10%.
     For that the whole scan must show it, and it does. Their reading starts nothing: the user then chooses between the spot alone (rule 5) and
     another gate for the regions at 10%.

## The long pilot at 20%, step 20,000: go on (read 23 Dec, 17:45; `pilot/20/early.txt`)

- **None of the five codes holds sulcal width at 20%:** .19, .15, .15, .26, .09 (seeds 16–20; untrained −.02). The rule says "go on to 50,000 steps".
- It is climbing slowly: median .06 at step 10,000, .15 at step 20,000. If that goes on it ends at about .4, and "still climbing" is likely.
- **The spot is not read at all** (−.01 to .00).
- Everything else is held by all five. Medians: brain .99, ventricle .94, burden .70, thickness .88, temporal .96, left–right .96.
- The runs go on, .32 s a step; the end is at about 20:15 and `pilotlong326.sh s326a20 end` reads the rule then. A look at step 30,000 (described
  only) decides whether the 16 regions of the 20% scans are cut meanwhile.

**A look at step 30,000** (18:36, `course/pilot20.json`; described only, the rule is read at step 50,000):

| own part, lower view, seeds 16–20 | step 10,000 | step 20,000 | step 24,000 | step 30,000 |
|---|---|---|---|---|
| sulcal width (20%) | .06 .04 .06 .08 .01 | .19 .15 .15 .26 .09 | .26 .21 .20 .45 .22 | .49 .42 .44 .57 .42 |
| the spot | .00 in all five | .00 in all five | −.01 to .00 | −.01 to .00 |

- **All five codes hold sulcal width at step 30,000; none did at step 20,000.** So at 20% E's network learns it late, it does not lose it. With runs of
  20,000 steps this would have been called lost. If it holds to the end, the rule sends us to 10%.
- At 40% it was held by step 12,000 (.35 at step 8,000 in the one code read there). Half the strength took between two and three times the steps.
- The spot shows no start at all.
- **What the 16 regions show together** (`union326.py`, `sizing/union.json`, 18:40; label reader on the voxels of all 16 regions, which cover every brain voxel):
  sulcal width .65 at 10% and .70 at 20%, the spot .70 and .69, as in the whole scan. So the scans at 10% hold both features; what fails in their gate
  is that single regions show sulcal width weakly. A gate on the regions together would pass, but that changes a rule and needs the user's word.
- **Prepared for both outcomes at 10%** (18:41–18:46). `allowed326.sh` says from the pilots' files whether the test may run on a set of scans (972 made-up
  cases, none wrong); `go326.sh` and `submit326.sh` ask it. For the spot alone (rule 5: sulcal width not lost even at 10%) it allows the scans at 40%,
  whose regions are on the cluster. The start script passes its rehearsal with that branch, and the dry run of the submission passes.
  `gate_together326.py` holds the other gate for the scans at 10%. **It is not used without the user's word.**

## The long pilot at 20%, read at its end: sulcal width is learned, the spot is not (23 Dec, 20:19; `pilot/20/read.txt`)

| own part, lower view, seeds 16–20 | step 20,000 | step 30,000 | step 40,000 | step 50,000 |
|---|---|---|---|---|
| sulcal width (20%) | .19 .15 .15 .26 .09 | .49 .42 .44 .57 .42 | .59 .52 .53 .63 .58 | .62 .56 .54 .64 .56 |
| the spot | −.01 to .00 | −.01 to .00 | −.01 to .00 | −.02 to .00 |

- **The rule:** sulcal width is held by 5 of 5 at 50,000 steps (0 of 5 at 20,000), so the next lower strength follows. The spot is held by 0 of 5 at
  both lengths and is not climbing: still missed.
- **Faint and spread over the brain means late, not lost.** At 40% the best network held it by step 12,000, at 20% between steps 24,000 and 30,000.
  My guess at step 20,000 ("ends at about .4, still climbing") was too low.
- All other features are held by all five to the end. Four of them fall a little after step 30,000, medians: brain size .99 to .89, left–right .96 to
  .88, burden .72 to .65, ventricles .94 to .90. Not explained; far above the bar.
- The five runs are sound: right trainer and arguments, the loss ends at 2% of its step-50 value, no jump at the restart (step 11,000).
- **Next, by the rule: the five runs at 10%.** Started 20:20 (`startpilot326.sh s326a10`, PID 2367934, log `logs/long_pilot_a10.log`), .3 s a step:
  step 20,000 at about 22:05, the end at about 00:45. `pilotlong326.sh` waits for both and reads the rule.

## The region runs begin with the two regions that contain the spot (23 Dec, 20:28; written before any region run, and before the runs at 10% were read)

- **Why.** Only g01 and g09 show the spot (.75 and .77; the other 14 nothing), so only they can learn it. The other 14 are 140 of the 160 jobs.
- **Checked** (`pair326.py`, `sizing/pair.txt`): two regions side by side read the spot nearly as all 16 do. Stage 302's codes stand in for g09, five
  seeds each. Codes that hold it: .65 .61 .71 .59 .71 from two regions, .68 .59 .71 .64 .71 from 16. Codes that lost it: .07 .28 .02 .18 .15 and
  .01 .29 .12 .13 .21. The other 14 regions add at most .10.
- **First part:** g01 and g09, both kinds of batches, seeds 6–10: 20 jobs. A pair of codes is read side by side at the lengths of the rules.
- **A kind of batches is ruled out for the spot** when, at 20,000 and at 50,000 steps alike, at most 1 of its 5 pairs reads .25 or more, and it is not
  climbing. The bar is .25, not .40, because the other 14 regions can add up to .10. (First written as .30, before the codes that lost the spot were
  checked; changed at 20:45, before any region run.)
- **Both kinds ruled out:** rule 2 says "not given back" for the spot. The other 14 regions are not trained for it.
- **Otherwise** the other 14 regions follow, and rules 2 to 4 are read on all 16 as written. The pair alone never says "given back".
- The gates hold for the first part too: the trainer and arguments, the loss, brain size held by at least 4 of 5 pairs, untrained pairs below .40.
- The whole-brain runs on this PC start with the 20 of 11 units (rule 1). The 10 of 128 units come last, as only rule 3 needs them.
- **If the network also misses sulcal width at 10%,** the user decides, as written at 17:12. Both choices (the spot alone, or both features with another
  gate) can begin with the same runs on the scans at 10%: the whole-brain runs and these 20 jobs.
- **Prepared for this order** (20:28–20:48; no job submitted, nothing on the cluster changed). `submit326.sh TAG first|rest` (20 or 140 jobs), `first326.py`
  (reads the first part), `wait326.sh TAG first|all`, `go326.sh` (starts this PC's 30 runs, the first part and its watcher), `rest326.sh` (the other 14
  regions; it refuses unless the first part says that they follow), `gate_ok326.py` (which part the scans' gate allows), `banks326.sh TAG "01 09"`.
  `test_first326.py`: the gates pass on finished stand-in runs, every branch of the rule is as written, four planted faults are found. The real checks
  of the submission pass (`DRY=1`, 20:30). The whole chain passes its rehearsal with stand-ins (20:48): 20 jobs, copied back, read, then the other
  140; every second start is refused.

## The long pilot at 10%, step 20,000: go on (read 23 Dec, 22:12; `pilot/10/early.txt`; noted 22:13)

- **None of the five codes holds sulcal width at 10%, and there is no start yet:** −.02 at steps 10,000 and 20,000 in all five, the same as untrained.
  (At 20% it was at .01 to .08 by step 10,000 and .09 to .26 by step 20,000.) The rule says "go on to 50,000 steps".
- The spot is not read at all (−.01 to .00). Everything else is held by all five, as at 20%. Medians: brain .99, ventricle .94, burden .70,
  thickness .89, temporal .96, left–right .96.
- The five runs are sound so far: right trainer and arguments, the loss still falls, no odd line in the logs, .30 s a step. The end is at about
  00:35, the reading at about 00:45.

## Half the strength takes four times the steps (23 Dec, 22:31–22:45; described only, no rule reads it)

- **Why.** At 10% nothing had begun by step 20,000. Is that lost, or later still? The finished runs at 100%, 40% and 20% (E's network, whole brain,
  look-alike batches, the same seeds 16–20) were read at more steps (`course326.py`) and compared (`late326.py`).

  | sulcal width at | step at which its own part reads .40, median (lowest to highest) |
  |---|---|
  | 100% (stage 302's runs) | before step 2,000, the first network kept (.60 there) |
  | 40% (the first pilot) | 7,994 (6,301 to 8,698) |
  | 20% (the long pilot) | 28,895 (23,032 to 29,574) |

- **The curve at 20% is the curve at 40% with four times the steps:** 4.0 (3.2 to 4.9 with the five seeds redrawn). So the steps needed go with one over
  the strength squared, that is one over the feature's variance. (The note of 18:36 said two to three times; fewer steps had been read then.)
- **Checked at full strength, with the prediction written first** (`course/late_full_prediction.txt`, 22:33; read by 22:41): at step 2,000 the codes should
  read .61 (.49 to .68). They read .60 (.59 to .66). As a factor from 100% to 40%: 5.9 (5.5 to 8.4); the square says 6.25.
- **Picture:** `course/late.png` (`draw_late326.py`; numbers in `course/late.csv`). With the steps multiplied by the strength squared the lines fall on one another.
- **Prediction for 10%, written before anything after step 20,000 was read** (`course/late_prediction.txt`, 22:31): .05 at step 50,000 (.03 to .07), and .40 at
  about step 117,000 (93,000 to 120,000). The rule's word would then be "missed", but it would mean "not by step 50,000", not "lost".
- **What follows.**
  1. A loss read after 20,000 steps means "not by then". That holds for stage 295's losses too (the older recipe; its learning times are not measured).
  2. Sulcal width at 10% is a poor second feature for the region test: the test's runs stop at 50,000 steps, long before the whole brain's turn. **My advice
     changes: the spot alone, on the scans at 40%, whatever the pilot at 10% says.** If the pilot says "missed", the user decides, as written at 17:12.
  3. A guess, not shown: the steps needed go with one over the feature's share of what the network sees. A region makes the share of a feature in one place
     larger and leaves that of a widespread one as it is. Then regions help with the spot, and not with faint sulcal width. The region test asks just that.
- **Limits:** one feature, three strengths. The runs at 40% have stage 295's scans (no spot) and 10 units, the others 11 and the spot. At full strength
  the untrained code already reads .08, and no network before step 2,000 was kept.
- **The five runs can go on later.** The trainer deletes its saved state when a run ends, so a loop keeps the last one (step 49,000) in
  `/data/natalia/synthetic_banks/stage326/keep10/` (hard links, 57 MB; since 22:44). Going on to 150,000 steps would test the prediction (about 8 hours on
  this PC). Not started; it needs the user's word.

## The user's choice: the spot alone, on the scans at 40% (24 Dec, 00:10; written before the runs at 10% were read at their end)

- Asked on 23 Dec at 22:50: "If the 10% runs miss sulcal width, may I still start the main test for the tiny spot tonight on the 40% scans, with 20 jobs
  on Run:ai for the two regions that contain the spot and 30 whole-brain runs on this PC?" The user: **"Yes, start it".** Kept in
  `gates/s326a40/word.txt`, which `allowed326.sh` asks for.
- **So the test starts on the scans at 40% as soon as the runs at 10% are read at their end, whatever they say about sulcal width.** Only the spot can still
  stop it there: if 2 or more of the five codes hold it, or it is still climbing, the region runs wait for the user (rule 5 of 23 Dec, 12:05).
- **What the test decides:** rules 1 to 4 for the spot. The best network does not lose sulcal width at 40%, so rule 1 will most likely say "not lost" and it
  gets no other verdict.
- **Covered by this yes:** the 30 whole-brain runs here and the 20 region jobs. If the first part then says that the other 14 regions follow, the user sees
  that result first and is asked again.

## A kind of batches that is ruled out is not trained further (24 Dec, 00:23; written before any region run; the scripts do it since 01:00)

- The first part can rule out one kind of batches and not the other. Rule 2 takes the better kind, and a kind that is ruled out holds the spot in at most 1
  of 5 codes. Its other 14 regions can therefore not change any verdict.
- **So the other 14 regions are trained only with the kinds that are not ruled out:** 70 jobs if one kind is ruled out, 140 if none is. In rule 2 a ruled-out
  kind counts with its two regions.
- This rests on sulcal width needing no region verdict at 40%. If rule 1 says "lost" for it after all, its regions need both kinds, and the user is asked.

## The long pilot at 10%, read at its end: nothing is learned, and my prediction failed (24 Dec, read 00:35, noted 00:46; `pilot/10/read.txt`, `course/late.txt`)

| own part, lower view, seeds 16–20 | step 10,000 | 20,000 | 30,000 | 40,000 | 50,000 |
|---|---|---|---|---|---|
| sulcal width (10%), all five codes | −.03 to −.02 | −.02 to −.01 | −.02 to −.01 | −.01 | −.01 |
| the spot, all five codes | −.01 to .00 | −.01 to .00 | −.01 to .00 | −.01 to .00 | −.01 |

- **The rule:** both features are held by 0 of 5 at both lengths and neither is climbing: missed. The test starts on the user's word, on the scans at 40%.
- **My prediction of 22:31 failed.** It said .05 (.03 to .07) for sulcal width at step 50,000. All five codes read −.01, as untrained ones do. At 20% the first signs
  were there by step 8,000 to 10,000 (.01 to .08), so at four times the steps they were due here by step 40,000. From 20% to 10% the cost is therefore more
  than six times the steps, or sulcal width is never learned at 10%.
- **So "half the strength, four times the steps" holds from 100% down to 20% and not below.** It is not a general rule as it stands, and "late, not lost" must
  not be said of every faint feature. Stage 259 already had such a case: its three failed codes never gained burden's own part in 200,000 steps.
- The runs are sound: right trainer and arguments, loss at 2–3% of its step-50 value. Everything else is held to the end; medians at steps 30,000 and 50,000:
  brain .99 and .88, ventricles .94 and .90, burden .71 and .70, thickness .91 and .89, temporal .96 and .94, left–right .96 and .90.
- The saved states of step 49,000 are kept for all five seeds (`/data/natalia/synthetic_banks/stage326/keep10/`, checked 00:34). Going on to 150,000 steps would
  show whether it is late or never. It needs the user's word, and this PC is busy with the test until about 02:00 on 25 Dec.

## The test has started, for the spot alone, on the scans at 40% (24 Dec, 00:36–00:39)

- `go326.sh s326a40`: the submission's checks pass; the scans are copied to the fast disk and compared file by file.
- **Here:** 30 whole-brain runs, five at a time, since 00:37:01 (PID 2508212, `logs/long_whole_a40.log`). First 20 with 11 units, then 10 with 128. About .30 s a step.
- **Run:ai:** 20 jobs for g01 and g09 sent by 00:38:28, none failed (`logs/submit_s326a40_first.log`). 18 were training within a minute, .29 to .36 s a step on V100s:
  about 4.5 hours each. The watcher (PID 2509200, `logs/wait_s326a40_first.log`) looks every 10 minutes, copies the runs back and reads the first part.
- **At 01:00:** 17 region runs train, at steps 4,900 to 5,500 and .24 to .27 s a step, so to about 04:30. Three wait for a card: g09 seed 10 with both kinds of batches, and g01 seed 10 with
  look-alike batches, which the scheduler moved after 11 seconds. At 01:11 that one trains again, from step 0 (step 2,000), and two wait.
- **At 01:22 all 20 train:** 17 are at steps 9,600 to 10,700, the three late ones at 1,650 to 4,650. Six times a moved run went on from its saved state. The first part should be read at about 05:00.

## A prediction for the region runs, on file before any was read (24 Dec, 00:46; described only, no rule reads it; noted 00:57)

- **The question.** Point 3 of 23 Dec, 22:45: the steps a feature needs go with one over its share of what the network sees. A region makes a local feature's
  share larger. If that is why regions help, the share should say when each region learns the spot.
- **The share** (`share326.py`, one measure fixed before it was computed): the variance between people of what the spot adds to the scans, over the variance of the
  whole scans, on the voxels the network sees; geometric mean of T1 and FLAIR; 600 test people.

  | what the network sees | the spot's share | against stage 302's cube |
  |---|---|---|
  | stage 302's cube, placed on the spot | .00139 | 1 |
  | g01 | .00133 | 1.0 times less |
  | g09 | .00069 | 2.0 times less |
  | whole brain | .00013 | 10.6 times less |

- **The cube's curves** (stage 302's ten region runs with random batches, read every 2,000 steps, `course/cube.json`; at step 20,000 equal to the known reads in all ten):
  .40 is reached at step 7,246 to 15,992 in nine seeds and not by 20,000 in one. The cube's test scans had been deleted at the user's word; they were rebuilt in the
  scratch folder for this reading (checksums as in the kept manifest) and deleted again.
- **Prediction** (`course/regions_prediction.txt`), random batches, the cube's curves stretched by the share. g01: .40 at about step 10,000, .55 (.29 to .66) at step 20,000. g09: .40 at about
  step 19,000, .39 (.29 to .49) at step 20,000 and .54 at 50,000. The whole brain: .15 (.11 to .21) at step 50,000, .40 at about step 100,000.
- **Look-alike batches:** no prediction. In the cube they showed nothing by step 20,000 in any of ten seeds, and those runs ended there.
- **If the whole-brain prediction comes true,** the spot rises by more than .05 between steps 40,000 and 50,000 with random batches. Rule 1 then says "still climbing", not "lost".
- **Caution:** the same idea has just failed for sulcal width at 10%, so I give this one an even chance.

## Scripts for the smaller second part (24 Dec, 00:50–01:08; tested on stand-ins, nothing was sent)

- `first326.py` now ends with the line "KINDS THAT FOLLOW" (random, alike, both, or none). `submit326.sh TAG rest` takes the kinds from that line. **It refuses without the user's
  words in `gates/TAG/word_rest.txt`.** `wait326.sh` waits for 160 or 90 runs. `scorelong326.py` lets a ruled-out kind stand with its two regions and writes "-" for regions that were not trained.
- Tests: `test_first326.py` passes, with the new line in every branch. Old and new first-part readers give the same numbers on the same stand-in codes; so do the old and new full scorers when no kind is
  ruled out. With look-alike batches ruled out the full scorer names the same verdicts for the spot. The chain with stand-ins for Run:ai refuses without the user's words, then sends 70 jobs:
  the 14 other regions, random batches, 5 seeds, no name twice. It refuses a second start.
- The watcher that runs now was started before the change. It needs none of it: it waits for the 20 runs and then calls the new `first326.py`.

## The long runs begin to learn their training people by heart (24 Dec, 01:22; described only, no rule reads it)

- **Why I looked.** In the 10% and 20% runs the trainer's own quick linear reads fall from about step 30,000 on (brain size from .95 to between .2 and .5) while the training loss goes on falling. The full reads of the
  other features fall a little too (at 10%, steps 30,000 to 50,000: brain .99 to .88, the others by .01 to .06; all stay well above .40).
- **The measure:** how well a person's T1 code finds their own FLAIR code among their 31 nearest neighbours (stage 316's matching loss, unchanged; lower is better), on the 1,000 test people and on 1,000 of the 2,000
  training people. Seeds 16–20, medians (`match326.py`, `course/match.txt`).

  | scans, people | 10,000 | 20,000 | 30,000 | 40,000 | 50,000 |
  |---|---|---|---|---|---|
  | 20%, new people | 0.87 | 0.64 | 0.56 | 0.47 | 0.43 |
  | 20%, training people | 0.77 | 0.52 | 0.37 | 0.23 | 0.16 |
  | 10%, new people | 0.85 | 0.64 | 0.59 | 0.51 | 0.50 |
  | 10%, training people | 0.79 | 0.51 | 0.40 | 0.25 | 0.20 |

- **What it says.** The distance between training and new people grows from 0.07 at step 10,000 to 0.30 at step 50,000 at 10%, and from 0.09 to 0.27 at 20%. The networks still get
  better on new people, ever more slowly: the best step on new people is 50,000 in 5 of 5 runs at 20% and in 4 of 5 at 10%.
- **So more steps on the same 2,000 people may not settle "later or never" at 10%.** They would teach the network more and more about those people.
- **It does not show that memorising is the reason.** Stages 250 and 259 trained the older recipe on ten times the people, where nothing was memorised, and it still lost burden in 3 of 10 codes after 200,000 steps.

## The first part, read: look-alike batches give the spot in 4 of 5 pairs, random batches in none (24 Dec, read by the watcher 04:59, checked 05:00–05:14, noted 05:14; `run/first_s326a40.txt`)

- **The rule's word: the other 14 regions follow, with look-alike batches only.** Random batches are ruled out. All gates pass (20 runs, right trainer and arguments, 50,000 steps; the loss fell; brain size held in 5 of 5; untrained pairs
  read the spot at most .03). Moved runs went on 16 times from their saved state, once from step 0.

  | the spot (R², lower of T1 and FLAIR), seeds 6–10 | 20,000 | 40,000 | 50,000 | held at 50,000 |
  |---|---|---|---|---|
  | g01 and g09, look-alike batches | .00 −.00 −.02 .06 −.01 | .60 .27 .20 .59 −.01 | .67 .56 .53 .63 .19 | 4 of 5, still climbing |
  | g01 and g09, random batches | all .00 | all .00 to .01 | all .00 to .01 | 0 of 5 |
  | whole brain, look-alike batches (early look, below) | all .00 to −.01 | all .00 to −.01 | all .00 to −.01 | 0 of 5 |

- **It sits in g09 alone:** .55 .51 .42 .50 .16 at step 50,000. g01 never shows it, with either kind.
- **This is not yet "given back".** The rule reads all 16 regions side by side, and rule 1 needs the 20 whole-brain runs.

**Checks (described only)**
- The kinds are not mixed up: arguments, log lines and losses agree in all 20 runs (31 neighbours or 1,999).
- A second reader that shares no code with the first (`check_first326.py`, `course/first_check.txt`) reads g09 with look-alikes at .54 .51 .40 .49 .14, and every other cell at zero or below at step 50,000. With the people shuffled it reads at most .01.
- **An early look at rule 1** (`course/whole_early.json`): the five finished whole-brain runs with look-alike batches (same seeds, same length) read −.01 to .00 at every step. The other 15 of rule 1 still train.
- By scan type (`course/first_course.json`): the FLAIR code shows a little of the spot before any training (.07 to .22; T1 at most .03). With random batches it shows .20 to .38 at step 10,000 and nothing from step 20,000 on: training takes it out.
  With look-alike batches it comes up in both scan types from step 30,000 on.
- Picture: `course/first.png` (`draw_first326.py`).

**My prediction of 00:46 failed on every point** (`course/regions.txt`)
- It said: random batches, g01 at about step 10,000 and g09 at about 19,000, 4 of 5 held at the end. It is 0 of 5 in both. The region with the larger share (g01) is the one that never learns the spot. **So a feature's share of the variation does not say
  when it is learned.** The idea is dropped.
- A guess made after the result fails as well: that the spot is learned where the training loss stays high because people are hard to tell apart without it. g09 fits (loss 5.0 at the end with look-alikes, 2.8 in g01, .7 to .9 with random batches). Stage
  302's cube does not: random batches learned the spot there at a loss near 1, look-alikes had not by step 20,000 at a loss near 4. **I have no explanation that covers both.**

**What it means**
- Stage 302 placed a region on the spot, and there random batches worked (7 of 10) and look-alikes had not by step 20,000 (0 of 10). In regions fixed in advance it is the other way round. **Which kind of batches works is not a property of the feature; a test
  needs both kinds, and more than 20,000 steps.**
- Next, if the user says yes: the other 14 regions with look-alike batches, seeds 6–10: 70 jobs, about 250 GPU hours (3.6 h each). `DRY=1 bash submit326.sh s326a40 rest` passes every check (05:09).
- **A slip of mine, 05:08:** I called `submit326.sh s326a40 rest dry`. The switch is `DRY=1` in front, so this was the real command. It refused, because the user's words are not on file, and nothing was sent (checked in the job list). The script now refuses a third word.

## The whole-brain codes with random batches, an early look: 0 of 5 as well (24 Dec, read 07:51, noted 08:05; described only)

- **Half of rule 1 is in: the whole-brain code has the spot in 0 of 5 runs with each kind of batches.** Five more of its 20 runs are done (random batches, seeds 6–10, 50,000 steps). They read
  −.01 to .00 at every step and in both scan types (`course/whole_early_random.json`, `course/first_course.json`). The second reader says the same (`course/first_check.txt`); with the people shuffled it reads at most .00.
- The runs are sound: right trainer and arguments, 1,999 neighbours, the loss falls from about 6 to .12, 25 kept networks each, none restarted.
- **All ten codes hold the other seven features.** Medians at step 50,000 (look-alikes, random batches): brain .85, .85; ventricles .89, .81; burden .60, .61; thickness .88, .84; temporal .93, .91; left–right .90, .88;
  sulcal width (40%) .76, .67. So the spot is the only feature that is missing, and the whole-brain code is not short of training.
- The two regions' FLAIR codes show a trace of the spot at step 10,000 (.20 to .38 with random batches). The whole-brain codes never do (at most .00).
- Rule 1 says "lost" for a kind at 2 of 10 or fewer, so three or more of the last five would have to hold the spot to change it.
- `course/first.png` is redrawn with all ten in one line (`course_first326.py`, `draw_first326.py`).
- **The rest is earlier than I wrote:** the card is ours alone now (0.22 s a step), so seeds 11–15 end at about 14:15 and the ten 128-unit runs at about 20:30 on 24 Dec, not 02:00 on 25 Dec.

## What else the two regions learn: a likely reason why only one gets the spot (24 Dec, 08:02–08:36, noted 08:37; described only, an idea made up after the result)

- **The two regions show the spot equally well** to a reader trained with the labels (.75 in g01, .77 in g09; `gates/s326a40/size.txt`). They differ in what else they show. g01 also shows thickness (.52), sulcal width (.49)
  and left–right (.88). g09 shows none of these (.06, −.01, .26); it shows the ventricles (.50) and burden (.65).
- **What they learn with look-alike batches** (`features326.py`, `course/features.txt`; median own part of five codes, lower of T1 and FLAIR; picture `course/turn.png`):

  | | step 10,000 | 20,000 | 30,000 | 40,000 | 50,000 |
  |---|---|---|---|---|---|
  | g01: thickness | .58 | .83 | .89 | .89 | .91 |
  | g01: sulcal width | .08 | .22 | .42 | .46 | .48 |
  | **g01: the spot** | −.01 | −.01 | −.01 | −.01 | **−.01** |
  | g09: thickness, sulcal width | .00, −.01 | .00, −.01 | .00, −.01 | .00, −.01 | .01, −.01 |
  | g09: burden | .28 | .29 | .29 | .33 | .38 |
  | **g09: the spot** | .00 | .00 | .00 | .22 | **.50** |

- **The idea: features are learned in turn, the stronger ones first, and a small one comes only when nothing stronger is still being learned.** A region then helps when it has fewer of them. In the whole brain the spot stands behind seven others.
- **One prediction was written before looking** (`course/queue_prediction.txt`, 08:16): stage 302's cube networks with look-alike batches, which showed no spot at step 20,000, were still learning the fine anatomy when they stopped. **It holds in all
  five** (seeds 6–10, `course/cube_alike.json`): from step 12,000 to 20,000 thickness rises from .20 to .39 and sulcal width from .30 to .51, the spot stays at −.01. So "look-alikes fail in the cube" (stage 302) was read in the middle of training.
- **What the idea does not explain: random batches.** In g09 they have nothing else fine to learn either, and the spot does not come in 50,000 steps (burden rises from .32 to .40). In the cube they learn the spot first (.40 at about step 10,000) while
  thickness (.17) and sulcal width (.39) lag behind.
- **The loss says there may be two ways, not one** (median of five runs, mean of the last 1,000 steps; read 08:57). In g01 with look-alikes it still falls at the end (3.17 at step 40,000, 2.81 at 50,000): that network was not finished. In the whole brain
  it is nearly used up (.20 with look-alikes, .12 with random batches): there the seven stronger features already tell people apart, and the spot has almost nothing to add. In both cases stronger features are in the way, by taking the time or by taking the gain.
  The loss does not explain random batches: the cube learned the spot at a lower loss (1.46 at step 8,000) than g09 ever left unused (2.78 there, .88 at the end).
- **What it does not show.** g01 and g09 differ in more than these two features. By step 40,000 g01's thickness and sulcal width are nearly flat, and the spot still does not come within 10,000 more steps (g09 needed 20,000 to 30,000 after its other
  features were flat). A full code (8 units) would look the same as a turn that has not come. **The direct test is to hide the other features and keep the people and the spot: stage 335's rules.**

## Rule 1, read: the whole-brain code loses the spot in all 20 runs (24 Dec, read 14:34, noted 14:38; `run/rule1_s326a40.txt`)

- **The rule's word for the spot: lost.** It is held in 0 of 10 codes with look-alike batches and in 0 of 10 with random ones, at 20,000, 40,000 and 50,000 steps. Every read lies between −.02 and .00, and nothing climbs. All gates pass (20 runs,
  right trainer and arguments, 50,000 steps, none restarted; the loss ends at .03 of its step-50 value or lower; brain size held in 20 of 20).
- **The rule's word for sulcal width at 40%: not lost** (held in 20 of 20). As known since the pilot, so rules 2–4 say nothing about it on these scans, and the other 14 regions need look-alike batches only
  (the condition of 24 Dec, 00:23, is met).
- **The spot is the only feature that is missing.** All 20 codes hold the other seven own parts. A reader trained with the labels finds the spot in the same whole-brain scans at .69.
- A second reader that shares no code with the first agrees on the ten new codes (`check_rule1.py`, `course/rule1_check.txt`): the spot −.01 to .00, sulcal width .58 to .77, the spot with the people shuffled at most .00.

**The 128-unit codes come before the other 14 regions**
- The ten whole-brain runs of 128 units (rule 3) train on this PC since 14:20: look-alike batches until about 17:40, random ones until about 20:45. `rule3_326.py` reads them on their own, with the labels, bars and gates of the final verdict
  (`wait_rule3.sh`; tried on the 11-unit codes, before any 128-unit code existed).
- **The 70 Run:ai jobs can only lead to "the regions give the spot back" if rule 3 says "it is the regions"** (at most 1 of 5 codes hold the spot, with each kind of batches). With any other word of rule 3 "given back" does not count for the regions, whatever
  the other 14 show. So the wide codes should be read first. I saw this only now: this morning I advised the user to start the 70 jobs at once.
- **They also bear on stage 335.** Stronger features could keep the spot out by filling the code (then 128 units help) or by taking the time or the gain (then they do not).
- My expectation stands as written on 23 Dec: 1 in 10 that the wide code holds it.

## The 128-unit codes with look-alike batches, a first look: 0 of 5 (24 Dec, read 17:41, noted 17:46; described only, rule 3 waits for the other five)

- **A code nearly twelve times as large does not bring the spot back.** All five whole-brain codes of 128 units with look-alike batches read it at −.01 to .00 at 20,000, 40,000 and 50,000 steps, with either reading. Nothing climbs. The runs are sound (right
  trainer and arguments, loss at .02 of its step-50 value or lower).
- **They hold the other seven features better than the 11-unit codes** (median own part at step 50,000, 128 units against the ten 11-unit codes): brain .99 against .87, burden .75 against .65, sulcal width .80 against .75, left–right .95 against .89.
- Two readers that share no code with the stage's agree (`check_rule3.py`, `course/rule3_check.txt`): the spot −.04 to .00, sulcal width .79 to .81.
- **What it says about the reason.** With 128 units the code is not full, and the spot still does not come. So in the whole brain a full code is not what keeps it out. The training loss is nearly used up here too (mean of the last 1,000 steps, median of the same
  five seeds: .14, against .20 with 11 units): the other features already tell people apart. That fits "nothing left to gain", and stage 335 tests it.
- The five runs with random batches train until about 20:45; then `wait_rule3.sh` reads rule 3.

## Rule 3, read: 128 units lose the spot as well, so it is the regions (24 Dec, read 20:45, noted 20:48; `run/rule3_s326a40.txt`)

- **The rule's word for the spot: "it is the regions"**, if rule 2 says that the regions give it back. It is held in 0 of 5 whole-brain codes of 128 units with look-alike batches and in 0 of 5 with random ones, at 20,000, 40,000 and 50,000 steps, with
  either reading. Every read lies between −.02 and .00 and nothing climbs. All gates pass (10 runs, right trainer and arguments, 50,000 steps, none restarted; the loss ends at .02 of its step-50 value or lower; brain size held in 10 of 10; untrained codes −.00).
- **The other seven own parts are held in 10 of 10 codes,** and in the median better than with 11 units (step 50,000; look-alike/random, 128 units, then 11): brain .99/.98 and .87/.85, burden .75/.73 and .65/.62, sulcal width .80/.81 and .75/.68.
- Two readers that share no code with the stage's agree on all ten codes (`check_rule3.py`, `course/rule3_check.txt`): the spot −.04 to .00, sulcal width .79 to .81, the spot with the people shuffled at most .00.
- As expected on 23 Dec (1 in 10 that the wide code holds it).
- **So the condition for the other 14 regions is met:** with all 16 trained, rule 2 can now say "given back" and mean the regions. 70 Run:ai jobs, look-alike batches only; they wait for the user.
- **And a full code is not why the whole brain misses the spot,** with either kind of batches. The training loss is nearly used up (mean of the last 1,000 steps, median of seeds 6–10, look-alike/random: .14/.06 with 128 units, .20/.12 with 11).

### A preview of rules 2 and 4 (planned 20:48, before any of its numbers; described only, no rule is read from it)

- **Why.** The 70 jobs cost about 250 GPU hours. The two regions that show the spot are trained. Stage 300 has codes of the other 14 for the same people, so what the full test would show can be seen now, without training.
- **What.** Two sets beside the 11-unit whole-brain code (look-alike batches, seeds 6–10, step 50,000): **the pair** (g01 and g09 of this stage, look-alike batches, step 50,000) and **sixteen with stand-ins** (the pair and stage 300's other 14 regions: same people,
  network, units and look-alike batches, but the main scans, where sulcal width is at full strength, and 20,000 steps). Own parts, and rule 4's estimate with its own function (`effect326.py`, 100 studies, both views). Also the ten whole-brain networks side by side, from
  the list "Described, no verdict". `preview326.py`, results in `course/preview/`.
- **Expected.** The spot: held in 4 of 5 by the sixteen as by the pair (85%); the ten networks side by side below .05 (95%). The estimate: about .03 of the spot's .067 removed, "repaired" in both views (75%). The seed that does not hold the spot (.19) should remove little.
- **What it cannot replace.** The stand-ins come from other scans and shorter runs. The verdicts still need this stage's own 14 regions, and no rule changes, whatever the preview shows.

**What the preview shows** (own parts read 20:50, estimates 20:54 and 20:56, noted 21:01; no rule is read)
- **The spot is held in 4 of 5 seeds by the sixteen as by the pair** (pair .67 .56 .53 .63 .19, sixteen .65 .53 .53 .62 .27).
- **The whole-brain code with the pair beside it holds all eight own parts in 4 of 5 seeds,** with the sixteen as well. No whole-brain code does so alone (0 of 20 with 11 units, 0 of 10 with 128).
- **Many networks do not do what the regions do:** ten whole-brain networks side by side read the spot at −.01, with either kind of batches.
- **The estimate: rule 4 would say "repaired", but it is a partial repair.** Of the error that the spot causes (.069/.068, what the true spot removes) the pair takes away .029 [.013, .046] / .031 [.014, .048] and the sixteen .030 [.013, .047] / .032 [.015, .050]:
  a little under half. With the regions' people shuffled: at most .001. The seed that misses the spot keeps the largest error (T1 .086, the others .050 to .063).
- All as expected. So the full test would most likely say: the regions give the spot back, and the estimate is repaired.

### Why the estimate with the whole-brain code alone is so far off (planned 20:56, after the pair's numbers, before these; described only)

- **What I saw in the pair's numbers (20:54).** The whole-brain code alone leaves an error of .22 with the spot as a confounder and .15 without it. In stage 302 (codes of 20,000 steps) it was .09 and .02. So most of the error here is not the spot's.
- **My guess.** Longer training bends the code: the trainer's quick straight-line reads fall from about step 30,000 on, while the stage's flexible reader still finds everything. The estimator has fixed settings (128 kernel features, fixed penalties), so a bent code is adjusted for less well.
- **The check** (`course_effect326.py`, `course/effect_course.txt`; existing codes only): the same studies and estimator with the whole-brain codes at 10,000 to 50,000 steps, with 11 and 128 units and both kinds of batches; and the pair beside three of them.
- **Expected.** Without the spot as a confounder, the 11-unit code's error grows with training from about .02–.05 at step 20,000 to the .15 seen at 50,000 (90%); with random batches too (70%); 128 units leave less than 11 at step 50,000 (70%). Beside the other
  whole-brain codes the pair still removes .02 or more of the spot's own part (80%).
- **What hangs on it.** Rule 4 compares the error with the spot on and off, so it is safe from this. But the raw errors would make the whole-brain code look worse than it must be. The paper should then compare with the whole-brain code at its best length.

**What it shows: the small code folds, the large one does not** (estimates 21:16, reads 21:21, noted 21:23; no rule is read)

| whole-brain code, batches | step | error without the spot as a confounder | error with it | the spot's own part | seven features, straight line | flexible reader |
|---|---|---|---|---|---|---|
| 11 units, look-alike | 10,000 | .053 / .051 | .121 / .117 | .067 / .066 | .88 | .92 |
| | 20,000 | .032 / .031 | .101 / .098 | .068 / .067 | .91 | .95 |
| | 30,000 | .038 / .036 | .108 / .105 | .070 / .068 | .88 | .95 |
| | 40,000 | .101 / .101 | .169 / .168 | .068 / .068 | .67 | .91 |
| | 50,000 | .157 / .150 | .226 / .219 | .069 / .069 | .54 | .87 |
| 11 units, random | 20,000 | .153 / .151 | .217 / .216 | .064 / .065 | .43 | .89 |
| | 50,000 | .220 / .218 | .285 / .284 | .065 / .066 | .40 | .85 |
| 128 units, look-alike | 20,000 | .018 / .016 | .084 / .078 | .066 / .061 | .94 | .95 |
| | 50,000 | .009 / .007 | .076 / .069 | .066 / .062 | .95 | .95 |
| 128 units, random | 20,000 | .027 / .029 | .093 / .091 | .066 / .062 | .92 | .94 |
| | 50,000 | .019 / .017 | .083 / .078 | .064 / .061 | .94 | .95 |
| 11 units, look-alike, + pair | 20,000 | .025 / .024 | .064 / .060 | .039 / .036 | | |
| 128 units, look-alike, + pair | 50,000 | .008 / .004 | .044 / .035 | .036 / .030 | | |

(Errors: T1 / FLAIR, true effect 1, seeds 6–10, 100 studies; with all eight true features −.007. Reads: R² of the features' values, worse of T1 and FLAIR, mean of the seven, median of the seeds. `course/effect_course.txt`, `course/bend.txt`, `bend326.py`.)

- **After about step 30,000 the 11-unit code folds:** it still holds the seven features, but a straight line no longer finds them, and the estimate gets worse in step. With random batches it is folded by step 20,000. All as I had guessed.
- **The 128-unit code does not fold.** Without the spot as a confounder it is as good as the true features (.009 / .007). So all the error it leaves (.076 / .069) is the spot's.
- **Beside it the pair removes a little under half of the spot's error** (.066 → .036 / .062 → .030; with the pair's people shuffled .066 / .060) and all eight own parts are held in 4 of 5 seeds (the spot .63 .56 .55 .63 .23).
- **Rule 4 stays as written.** It compares the error with the spot on and off, and that part is the same with every whole-brain code (.064 to .070). When it is read, the 128-unit code is shown beside it, as the fair whole-brain code.
- **An idea for the paper (after the result).** A contrastive code can fail a causal estimate in two ways. A small feature is left out, whatever the size of the code: train regions. Or the feature is there, but folded, because the code is small: train a large code. Here the first costs .07; the
  second up to .22, and .03 with the best training length.
- **What it does not show.** One estimator with fixed settings (128 kernel features, fixed penalties); a better tuned one may use a folded code. One set of scans, five seeds.
- Picture of rules 1 and 3 and of this preview: `course/answer.png` (`draw_answer326.py`).
