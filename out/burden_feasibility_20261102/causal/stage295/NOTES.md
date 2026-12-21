# Stage 295: as a feature grows, when is it learned, and which part does the matched width drop?

Rules written 21 Dec 2026, 14:42–14:44 (desktop session ba02715e), before any bank of this stage was built and before
any training. Claimed 14:37. The user, on the paper: "i want this paper to be as general as possible instead of
trying to find a really specific failure mode", then "Write the rules" (answering "Shall I write the rules for the
feature-strength sweep as the next stage?"). Building, copying to CREATE and training each need the user's OK.
The user then asked "can we run this stage on runai?" and gave the OK at 15:47: "Build and submit" (answering
"Build the three banks and submit stage 295's 60 runs to Run:ai's A100s?"). See "Built and submitted" below.

## Why

- Stage 278: across 70 incomplete codes, the part lost is only ever burden's, sulcal's or the ventricle's.
- Stage 279 lowered sulcal to burden's image effect (bank S1, sulcal × 0.05). The recipe then read sulcal's own part
  in 0 of 20 codes, at 8 and at 10 units, and burden's in 20 of 20. So S1 showed a second way to lose a feature
  (never learned, at any width), but it could not test the main bank's way (lost in some seeds at 8 units, kept at
  10). Its notes say so: "No dose between × 0.05 and × 1 was trained."
- This stage trains the doses between. It asks two things:
  1. **Strength.** With spare room (10 units), at what dose does sulcal's own part come in?
  2. **Room.** At doses where 10-unit codes are complete, is the 8-unit code incomplete in some seeds, as on the
     main bank, and is the part it drops the weaker one, whichever that is?
- The general rule under test: **a code with room for one part too few drops the weakest part it could otherwise
  learn; a part below what the recipe learns is absent at any width.** Burden on the main bank would be one case.

## Terms

- **Own part:** a factor's own noise in the generator's graph, the part its parents do not predict.
- **Dose:** the factor by which the renderer's sulcal amplitude is multiplied (`build279.py --amp sulcal=DOSE`).
  The main bank is × 1; stage 279's S1 is × 0.05. Nothing else changes: the same subjects, latents and draws.
- **Complete:** stage 96's kernel rule, unchanged (the own parts' weakest direction and the ventricle–burden pair's
  weakest direction each read at .40 or more in both views, on the bank's 1,000 test subjects).
- **Held:** one own part's kernel R² (stage 278's `tally.py`, kept per part) is .40 or more in both views. A complete
  code holds every part.
- **Lost direction and shares:** as stage 278. The weakest direction among the seven own parts and the share of it
  on each part (mean of the two views). s is sulcal's share, b is burden's.
- **Cell:** one dose at one width: ten codes, seeds 6–15.

## Known before these rules

- **The two ends, under this stage's definitions** (read 21 Dec 14:40 from `stage279/scores.json` and
  `stage278/tally.json`; no new readout).

  | dose | units | sulcal held | burden held | complete | source |
  |---|---|---|---|---|---|
  | × 0.05 | 8 | 0 of 10 (reads −.13 to −.07) | 10 of 10 | 0 of 10 | stage 279, S1 |
  | × 0.05 | 10 | 0 of 10 (−.12 to −.09) | 10 of 10 | 0 of 10 | stage 279, S1 |
  | × 1 | 8 | 10 of 10 (lowest .52) | 7 of 10 | 6 of 10 | stage 76 B = stage 279's M, seeds 6–15 |
  | × 1 | 10 | 15 of 15 (lowest .74) | 15 of 15 | 15 of 15 | stages 85 and 97, seeds 36–40 and 66–75 |

  At × 1 the four incomplete 8-unit codes' lost direction is burden .55, ventricle .19, sulcal .16.
- **Sizing** (stage 279's `size/`, 60 subjects). Sulcal's image effect in T1 grows about in proportion to the dose:
  0.71 at × 0.04, 0.91 at × 0.05, 3.11 at × 0.18, 4.46 at × 0.25, 26.5 at × 1 (burden's is 0.89). A supervised linear
  reader of the scans finds sulcal's own part at .56 / .77 at × 0.05 and .78 / .85 at × 1.
- **Stage 279's lesson:** image effect and the supervised read did not say what the recipe learns. So the doses here
  are a fixed grid between the two ends, with one more dose placed by a rule below, not sized by image effect.
- **Stage 283** (a second local spot at two doses) finished training at 14:13 and was being scored while these
  rules were written. I have not seen any of its readings.

## The banks

| bank | dose | sulcal's image effect in T1, by the sizing |
|---|---|---|
| A10 | × 0.1 | about 1.8 (twice burden's) |
| A20 | × 0.2 | about 3.5 |
| A40 | × 0.4 | about 7 |

- Each step doubles the dose from S1's × 0.05; the last step to the main bank is × 2.5.
- Folders `bank_causal_nofield_fixedpos_s295a{10,20,40}`, built by stage 279's `build279.py` unchanged, residual
  channel by `residual_bank.py BANK t1_04 flair`. About 6.8 GB each.

## Gates on each bank, before any training

- **B0.** `build279.py` is the committed file (no change since stage 279), and stage 279's `test_build279.py` passes
  again: with no change the builder reproduces the main bank's first subjects exactly.
- **B1.** No subject's latents differ from the main bank's, in any split.
- **B2.** By `effect.py` on 120 test subjects: burden's image effect is within 5% of the main bank's 0.89, and
  sulcal's lies between S1's (0.83) and the main bank's (26.5) and rises with the dose.
- **B3.** `readable.py` reads sulcal's own part from the scans at .52 or more in the lower view.
- A bank that fails a gate is dropped and the notes say so. The other banks stand.

## Runs (only after the user's OK)

- The frozen recipe (tracked `warm.py`, sha256 69506dc92387…) with stage 76 B's flags, changed only in the bank and
  in `--content-units`: **8 and 10**. Seeds 6–15, 20,000 steps, evaluations every 2,000.
- Three banks are 60 runs: six A100 jobs of ten trainers on CREATE (stage 279's `job.sbatch`, about 3 h 20 min
  each). The refinement below adds at most 20 runs. (Amended 21 Dec, before any run: Run:ai's A100 nodes, twelve
  jobs of five trainers; see "Built and submitted".)
- **G1.** Every run's log ends with DONE at step 20,000 on an A100. A run that does not is named, never scored.
- **G2.** In the same scoring call, S1's twenty codes and the main bank's ten 8-unit codes are read again and give
  the table above. If not, nothing is read.

## Rules

- **R1, strength (each cell).** From the number of codes that hold sulcal's own part:
  - 0–2 of 10: **not learned.** 3–7: **learned in some seeds.** 8–10: **learned.**
  - Over the five doses (the two ends included), the words at 10 units must not step down as the dose rises. If
    they do: **not in order**, and the stage is reported cell by cell with no general reading.
- **A dose qualifies** for R2 and R3 when its 10-unit cell reads "learned" and at least 8 of its ten 10-unit codes
  are complete. (The main bank qualifies by the table above.)
- **R2, room (the new doses that qualify, pooled).** Complete codes at 10 units against 8 units, Fisher's exact
  test, one side.
  - p below .05: **the 8-unit code is complete less often; spare units restore it,** as on the main bank.
  - Otherwise, with two or three doses pooled: **no width effect shown.** With one dose: **not decided** (see
    Chance).
- **R3, which part (each qualifying new dose with at least two incomplete 8-unit codes).** Over those incomplete
  codes, stage 279's words:
  - s is .50 or more: **the loss moved to sulcal.** s from .25 to .50: **the loss is shared.**
  - s below .25 and b at .50 or more: **the loss stayed with burden.** Otherwise: **mixed.**
- **R4, the stage's reading,** from R2 and from R3 at the lowest qualifying new dose.
  - R2 passes and R3 reads "moved" or "shared": **the matched-width loss is not burden's alone: with room for one
    part too few, the code drops the weaker part.** ("Shared" is the weaker form and is named as such.)
  - R2 passes and R3 reads "stayed with burden" (after the extra dose, if the rule below calls for one): **the loss
    stays with burden, however weak sulcal is.** The general rule fails for sulcal.
  - R2 reads "no width effect shown": **the main bank's failure did not appear at these doses**; reported as it is.
  - No new dose qualifies, or R2 is "not decided", or R3 reads "mixed" or cannot be read: **not decided**, with
    every cell given.

## One more dose, placed by rule (fixed now, at most once)

- **If no new dose qualifies:** one bank at the geometric mean of the highest new dose that does not qualify and
  × 1 (after A40: × 0.63).
- **If a new dose qualifies, but at the lowest one R3 reads "stayed with burden" or cannot be read, and the dose
  below it does not qualify:** one bank at the geometric mean of those two doses (for example × 0.14 between A10
  and A20).
- Otherwise none. The new bank passes the same gates and trains the same twenty runs. The rules are then read
  again over all doses. Nothing else is added after results.

## Described, no verdict

- Per cell: how many codes hold sulcal's own part, how many hold burden's, how many are complete; each part's
  median read; s and b.
- The supervised reader's value for sulcal at each dose (gate B3), beside the codes' reads: at low doses the scans
  themselves hold less of it.
- "Held" at bars of .30 and .50 beside .40.
- When sulcal comes in: the trainer's own reading of sulcal at each of a run's ten evaluations.
- **Burden against sulcal at 8 units** (a lead from stage 279, where burden read .69 with sulcal out against .55):
  at each dose, burden's read in the codes that hold sulcal beside those that do not.

## Chance, computed before the rules were fixed (`chance295.py`, `chance.txt`; exact sums, ten codes per cell)

- **R1.** A part held at a true rate of .05 or less reads "not learned" in 98.8% of cells or more; at .95 or more
  it reads "learned" in 98.8%. At .10 or .90 the middle word comes up wrongly in 7%. So "learned in some seeds"
  means a rate clearly between .1 and .9, and a cell with 2 or 8 held sits near a line.
- **R2.** With no width effect it passes in at most 2.6% of cases. With the main bank's effect (.6 complete at 8
  units, .95 at 10) it passes in 43% with one dose, 81% with two and 94% with three. That is why one dose alone
  reads "not decided" and not "no width effect". The smallest gaps one dose can show are 4 → 9 and 6 → 10; the main
  bank's own 6 of 10 against 15 of 15 gives p = .017.
- **R3.** Two incomplete 8-unit codes are there in 95% of cases at a complete rate of .6, and 62% at .8. On the
  main bank sulcal's share is .44 or more in 2 of 16 incomplete codes and .15 on average (stage 278), so a mean of
  .50 for a part named in advance does not come from chance; "shared" is the weak reading.

## Plain explanations to keep in view

1. **Twenty thousand steps.** A part near the line may only be late: burden comes in at 6,000–18,000 steps. "Not
   learned" here means not by step 20,000.
2. **Less of it in the scans.** At low doses even a perfect code reads sulcal lower (the supervised reader: .56 in
   T1 at × 0.05), so the .40 bar is harder to reach. Gate B3 and the described bars are there for this.
3. **Burden changes too.** With sulcal weaker the lesion may be easier to find (burden read .70 at 10 units in S1
   against .65 on the main bank). So "the weaker part" is judged by the dose's order, not against a fixed burden.
4. **The residual channel** is recomputed per bank and may pick up a weak sulcal part differently at each dose.
5. **One recipe, one feature.** Sulcal is the only part that shrinks smoothly (stage 279's gates). E's network
   (stage 277) and the local spot (stage 283) are not in these rules.
6. **Ten seeds per cell,** the same seeds in every cell. Counts, not rates.

## Expectation (mine, before any result; low confidence throughout)

- R1: in order. × 0.1 not learned; × 0.2 even odds; × 0.4 learned. So one or two new doses qualify.
- R2: a width effect is there, but with one or two doses the rule reads it only about half the time.
- R3 at the lowest qualifying dose: "moved" or "shared" a little more likely than "stayed with burden". The recipe
  was tuned on a small spot, so near its line sulcal should be the fragile one.
- R4: "not burden's alone" about one in three; "not decided" about one in three; "stays with burden" one in five.
- The extra dose will probably be needed.

## What this stage does not cover

- A local feature (stage 283's spot), plain batches (the negatives' side of the picture), other networks, longer
  training. Each would be its own stage or an amendment written before this stage's results.

## Built and submitted (21 Dec, 15:48–16:38; no result of this stage exists yet)

### Two amendments, both before any run

- **Where it trains: Run:ai's A100 nodes, not CREATE** (the user's request). Twelve jobs of five trainers, one A100
  each (`--node-type A100`), in place of six CREATE jobs of ten. The trainer on Run:ai is the recipe's (sha256
  69506dc92387, checked), and the recipe is bit-identical between A100s on the two clusters (stage 279's arm M).
  Gate G1 already says "on an A100"; `job.sh` refuses any other GPU. No rule changed.
- **A10's jobs went out before A20 and A40 were measured** (16:07, to take a place in the queue). At that time A10
  passed B0, B1, B3 and B2 against both ends (S1 and the main bank). B2's order over all doses was read at 16:33,
  before any run had finished, and holds.

### The banks' gates (`gates.txt`, `gates.json`; all three pass)

| bank | dose | B1: redrawn subjects | B2: burden's E against the main bank's | B2: sulcal's E (T1 / FLAIR) | times burden's | B3: sulcal read from the scans |
|---|---|---|---|---|---|---|
| A10 | × 0.1 | 0 | 1.009 | 1.64 / 6.12 | 1.8 | .65 / .79 |
| A20 | × 0.2 | 0 | 1.009 | 3.31 / 12.44 | 3.7 | .70 (lower view) |
| A40 | × 0.4 | 0 | 1.007 | 7.34 / 28.07 | 8.2 | .74 (lower view) |

- **B0 passes:** `build279.py` is the committed file (608bb24b5c58) and `test_build279.py` passes again.
- Sulcal's E lies between S1's 0.83 and the main bank's 26.5 and rises with the dose.
- Each bank took 12–13 minutes to build and 4 to measure on the PC (`gates295.sh`, `gates.log`).

### On Run:ai

- **Copies** (`runai/copy_banks.sh`, `copy.log`): each bank is on the cluster with all 25 files' checksums equal
  (`READY295.json`).
- **Jobs** (`submit295.sh`, `submit_a*.log`; `runai/job.sh` is the cluster's `stage295/job.sh`, 44fae4ed5762):
  `burden-s295-{a10,a20,a40}-{8,10}-{a,b}`, seeds 6–10 (a) and 11–15 (b). A10's four at 16:07, A20's at 16:26,
  A40's at 16:38.
- **State at 16:38.** The three working A100 nodes were full (8 of 8 GPUs each; the fourth node is down).
  - `burden-s295-a10-8-a` started at 16:09 on an A100 and trains (step 1,500 at 16:29, 0.74 s a step: about four
    hours a job, slower than the 3.5 I had assumed).
  - Run:ai's own reports are not to be trusted today. That running job is "workload not found" and absent from
    the list. A20's four jobs are listed "Failed" with the message "There are issues with your connection to the
    cluster", yet each has a pod waiting for a GPU. A10's 8-b and 10-b are also "not found" and have no log: they
    are waiting or lost, and only a START line in their job log will tell.
- **Watcher** (`wait295.sh`, PID in `wait.pid`, lines in `wait.log`): every 10 minutes it counts DONE logs and the
  jobs' START lines. More than twelve START lines means the scheduler stopped a job and started it again; its
  unfinished runs then begin at step 0 (finished ones are kept). When every run is DONE it copies the runs back,
  compares checksums, saves each job's events and starts `score295.sh`.
- **Scoring** is written before any result: `score295.py` (bundles, stage 278's `tally.py`, gates G1 and G2, rules
  R1–R4, the extra dose's rule), `test_score295.py` (13 tests of the rules pass), `score295.sh`.
- **Disk:** the three banks take 20.4 GB on the PC, which leaves 9.9 GB free (95% used, 16:37).
- **Not done:** the kept-checkpoint reader for "when sulcal comes in" (described only; the trainer's log does not
  read sulcal, as in stage 296).

## Files

- `chance295.py`, `chance.txt` (the chance figures above).
- `design295.py`, `design295.png` (a picture of the design, drawn 21 Dec 14:55 at the user's request; no result).
- `gates295.sh`, `gates295.py`, `gates/`, `gates.json`, `gates.txt`, `gates.log`; `runai/job.sh`,
  `runai/copy_banks.sh`, `copy.log`; `submit295.sh`, `submit_a*.log`; `wait295.sh`, `wait.pid`, `wait.log`;
  `score295.py`, `score295.sh`, `test_score295.py`; later `logs/`, `run/scores.json`, `run/read.txt`.
