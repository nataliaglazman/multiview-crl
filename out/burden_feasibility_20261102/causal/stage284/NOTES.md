### Stage 284: does E's network make the matched width reliable? Ten more 8-unit seeds of stage 277's E8, read with its ten (training on the PC; claimed 21 Dec 08:00, rules written 21 Dec 08:01, before this stage's code or any of its runs; desktop session 3013c03b)

Offered "Run ten more 8-unit seeds on the PC to settle rule A?" after stage 277's reading, the user answered "Run ten
more seeds" (21 Dec, about 07:58).

- **Why.**
  - Stage 277 trained scan-only E512's network on the synthetic main bank with the frozen recipe's data pipeline: E's
    four stride-2 convolutions, flatten and one linear map; the scan alone; no TailCode, gauge, head or prediction
    term.
  - At 8 units (the matched width) 8 of 10 of its codes were complete, against the recipe's 6 of 10 (stage 76 B). Its
    rule A called 8 "unresolved". 9 or 10 would have said that E's network makes the matched width reliable, so that
    claim C4 ("No change to training makes the matched width reliable") must be reworded. 3 to 7 would have kept C4
    for this network too.
  - Ten more seeds make twenty codes.
- **Known before these rules:** every result in HANDOFF and the stage notes by 21 Dec 08:00, stage 277's results
  included. Its ten E8 codes: complete s6, s7, s8, s10, s12, s13, s14 and s15; s9 and s11 lack burden's own part
  entirely. Linear reading 8 of 10. Burden's own part comes in at 12,000–18,000 steps. R8 re-read as stage 116 stored
  it. Nothing of seeds 16–25.
- **Terms** (as stage 277):
  - **Own part:** the variation of a factor that its causes do not explain (its noise in the bank's causal model).
  - **Complete:** stage 96's kernel ridge reads the own-parts spectrum's last value (the R² of the least-recovered
    direction of the seven own parts) and the ventricle–burden plane's worst direction at .40 or more each, in both
    views, on the 1,000 test subjects (five folds).
  - **Holds:** the same with stage 96's ridge (linear) readout. Described beside; it never decides.

#### Arm

- **E8 at seeds 16–25.** Stage 267's trainer copy (`causal/stage267/warm.py`, sha256 cee2a4d38d02) unchanged, with
  stage 277's E8 command unchanged except the seed: `warm.py bank_causal_nofield_fixedpos runs/NAME cold 20000 2000
  --pool tail --t1key t1_04 --backbone ae --cut-residual --code-batches 500 --code-neighbours 31 --jitter 2 --rotate 3
  --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 8 --seed S`, S from 16 to 25.
  - Runs `ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_codebatch_predict0_c8_20k_s{16..25}`, on the PC's RTX 3090,
    five side by side, as stage 277's.
  - A seed is bookkeeping only: it pairs with nothing.
- **The twenty E8 codes:** stage 277's ten (s6–s15) and these ten (s16–s25).
- **Reference R8:** stage 76 B's ten 8-unit recipe codes (seeds 6–15, A100s; 6 of 10 complete, 5 hold), re-read in the
  same call.

#### Measure

- Each new run's bundle on the 1,000 test subjects, with stage 277's `bundle277.py` unchanged (sha 5d61926d4a48),
  and its pool export (the first 1,000 training subjects' and all test codes) for the top-1 description. No untrained
  twins: stage 277's twenty were all incomplete, with burden's own part absent.
- Stage 96's `nonlinear_complete.py measure`, unchanged (sha 741910a29996): one call with the twenty E8 codes and R8's
  ten, `--refs` as in stage 277.

#### Rule A2 (decides)

- **K20 = the number of complete codes among the twenty E8 codes.** As in stage 277, a run that fails gate L counts as
  not complete.

  | K20 | reading |
  |---|---|
  | 17 to 20 | **E's network makes the matched width reliable** (C4 must be reworded) |
  | 16 | **unresolved, and left so**: no more seeds; reported with its interval |
  | 15 or fewer | **no reliable change at the matched width** (C4 stands for this network too) |

- With stage 277's 8 of 10 counted, these cuts are rule A's cuts on the new ten alone. 9 or 10 new complete codes give
  17 or 18; 8 give 16; 7 or fewer give 15 or fewer. So the two readings cannot disagree, except that rule A's "worse"
  (0–2) reads "no reliable change" here; the two halves are then compared (described).
- **The linear reading** (L20 = codes that hold, of twenty) gets the same cuts and is reported beside it. The kernel
  reading decides.
- **Why these cuts.** Chance for twenty codes at a true rate p (binomial), and for the new ten given stage 277's 8:

  | | p = .6 (R8) | p = .7 | p = .8 | p = .9 | p = .95 |
  |---|---|---|---|---|---|
  | K20 ≥ 17 | 1.6% | 10.7% | 41.1% | 86.7% | 98.4% |
  | K20 = 16 | 3.5% | 13.0% | 21.8% | 9.0% | 1.3% |
  | K20 ≤ 15 | 94.9% | 76.2% | 37.0% | 4.3% | 0.3% |
  | new ten ≥ 9, given 8 of 10 | 4.6% | 14.9% | 37.6% | 73.6% | 91.4% |
  | new ten = 8, given 8 of 10 | 12.1% | 23.3% | 30.2% | 19.4% | 7.5% |
  | new ten ≤ 7, given 8 of 10 | 83.3% | 61.7% | 32.2% | 7.0% | 1.2% |

  - At the recipe's rate (.6), twenty codes read "reliable" in 1.6% of cases; at a rate of .9, they read "no reliable
    change" in 4.3%.
  - A true rate near .8 gives each word about equally often: twenty seeds cannot tell .8 from .9. "Reliable" means a
    rate that twenty seeds cannot tell from .9.
  - The rule reads E's rate, not its difference from R8 (as in stage 277). 17 of 20 against R8's 6 of 10 is not a
    proven difference (Fisher one-sided p = .14; 18 of 20, .076; 20 of 20, .008).
  - No new noise simulation is needed: the readout, the threshold and the bank are stage 277's.

#### Gates (if one fails, nothing it covers is read)

- **G (the scorer):** R8 reads 6 complete and 5 holding in the call, every code with stage 116's verdict in both
  readings.
- **G2 (stage 277's codes):** stage 277's ten E8 codes read in the call with stage 277's verdicts
  (`causal/stage277/a8.json`), code by code in both readings. The largest change of a value is reported.
- **C (the build):** the trainer is cee2a4d38d02, and `bundle277.py` and `nonlinear_complete.py` have the checksums
  above. `train284.sh`'s dry run prints `train277.sh`'s E8 commands with only the seed and the run name changed. No
  smoke run: the same trainer, flags and bundler ran twenty times in stage 277, after its gate C passed.
- **T (trained):** each new run's log ends in `DONE` after step 20,000, and it bundles the 1,000 test subjects. A run
  that crashes is run once more with the same seed and flags. Rule A2 needs all ten.
- **L (learning):** for each new run, the training InfoNCE's 50-step average at step 20,000 is at most half its
  step-50 value (stage 222's L1). A run that fails counts as not complete and is named.

#### Plain explanations, named first

1. **Chance**, as above.
2. **The GPU.** All twenty E8 codes train on the PC's 3090; R8 trained on A100s. The rule reads E's rate, not its
   difference from R8.
3. **Burden comes late** in E's network (stage 277: first read at .75 at 12,000–18,000 steps; s9 and s11 never). A
   code that would take burden's own part after step 20,000 counts as failing, as every code compared here does.
   Described: each new code's burden reading every 2,000 steps.
4. **Other jobs on the PC** slow the runs. They change nothing a run computes beyond the usual run-to-run noise of GPU
   arithmetic.

#### Described (no rule)

- Each new code's kernel and linear values (T1 / FLAIR), each own part's kernel R², and each incomplete code's weakest
  own part.
- The new ten alone by rule A's cuts, and the two halves compared (Fisher, two-sided).
- K20 against R8's 6 of 10 (Fisher, two-sided), and the exact 95% interval for E's rate on twenty.
- The trainer's burden reading every 2,000 steps, and the first step at .75.
- Finding the other view (stage 250's top-1, as in stage 277's amendment A1) for the new codes.
- Training InfoNCE at steps 50 and 20,000, and wall time.

#### Expectation (before results, low confidence)

- From stage 277's 8 of 10 alone (with a flat prior), the new ten read 9–10 with probability .33, 8 with .22 and 7 or
  fewer with .45. The likeliest single count is 8 (K20 = 16).
- My guess: **no reliable change** (K20 14–16). Both of stage 277's failures had no trace of burden's own part at
  step 20,000, and E's network takes burden's own part late, so a failure rate of .2–.3 is the plainest reading.

#### Runs as

- Ten runs on the PC's 3090, five side by side with 3 CPU threads each (`train284.sh`), about 1.7 hours per five, so
  about 3.5 hours. Then `score284.sh`: ten bundles, the one measure call, `summary284.py` (gates G, G2, T and L; rule
  A2; the linear reading; the halves) and `describe284.py`. Nothing leaves the PC; no cluster is used.

#### To build (as written before the build)

- `train284.sh`: the ten runs (stage 277's command at seeds 16–25), finished runs skipped, one log per run under
  `logs/`.
- `check284.sh`: gate C (the checksums, and the dry runs compared).
- `score284.sh`: the bundles (pool exports to `causal/stage284/pool/`), the measure call (`a20.json`),
  `summary284.py` with `test_summary284.py`, and `describe284.py` (stage 277's `describe277.py` functions on the
  twenty and R8).
- `wait284.sh`: waits on `train284.sh`'s PID, then runs `score284.sh`.

#### Built (21 Dec 08:05, before any run; nothing read)

- **Files** (sha256, first 12 characters): `train284.sh` c0cd4571c8ee, `check284.sh` e482d58b4b8a, `score284.sh`
  46d292f4b2bf, `wait284.sh` f3b28afe0242, `summary284.py` c09ccb378f2f, `test_summary284.py` 0e3849425ba0,
  `describe284.py` b45b21a07657. Used unchanged: stage 267's `warm.py` cee2a4d38d02, stage 277's `bundle277.py`
  5d61926d4a48, `summary277.py` ebec44cd05b6 and `describe277.py` 818a8b6fc3bc, stage 96's `nonlinear_complete.py`
  741910a29996. Gate G2's reference, stage 277's `a8.json`, is 922259c0a0ba.
- **Gate C passes** (`check284.txt`): the checksums above; `train284.sh`'s ten dry-run commands are `train277.sh`'s E8
  command with only the seed (16–25) and the run name changed; none of the ten runs, logs or bundles existed.
- **15 tests pass** (`python -m unittest test_summary284` from this folder): rule A2 at every boundary, rule A2 equal to
  rule A on the new ten for every count (rule A's "worse" reading "no change"), gates G and G2 on the stored rows and
  failing when one verdict changes, gate T for a run unfinished and one unscored, gate L counting a run as not complete,
  and the reading end to end on made-up new rows beside the real stored ones.
- `describe284.py`'s paths were run on three stored codes (stage 277's s6 and s9, R8's s6) in the scratchpad: they
  repeat `describe.txt` of stage 277 (s6 kernel burden .61 / .63; top-1 .985 / .970).
- **Running:** `train284.sh` started 08:05 (PID 207898 in `train.pid`, log `logs/train.log`). Another session's stage
  275 job (`parcel_warm.py`) shares the GPU, so the first steps ran at .31–.37 s per step, slower than stage 277's
  .25; about 3.5–4 hours for the ten. `wait284.sh` (PID 208165 in `wait.pid`, log `logs/wait.log`) runs `score284.sh`
  when `train284.sh` ends.

#### Results (read 21 Dec 12:55; desktop session 3013c03b)

- **Runs.** The ten new runs trained 08:05–12:13 on the PC's 3090, five side by side, 2.0–2.1 hours each (stage 277's
  took 1.7; stage 275's job shared the GPU). None crashed and none was rerun. `wait284.sh` scored them 12:15–12:52
  (`a20.txt`, `summary.txt`, `summary.json`, `describe.txt`). The seven files built at 08:05 and the four used
  unchanged kept their checksums.
- **Gates.**
  - **G passes:** R8 reads 6 complete and 5 holding, each code with stage 116's verdict in both readings.
  - **G2 passes:** stage 277's ten codes read with its verdicts in both readings. No value moved (largest change 0).
  - **T passes:** each new run's log ends in `DONE` after step 20,000, and all ten bundled.
  - **L passes:** every run's InfoNCE at step 20,000 is at most half its step-50 value (9.5–10.4 to .49–.65 in the
    new ten).
- **Rule A2: 16 of 20 complete** (8 of stage 277's ten and 8 of the new ten): **unresolved, and left so (no more
  seeds).** E's rate on twenty is .56–.94 (exact 95% interval).
  - Linear, beside: 16 of 20 hold, the same 16 codes. The same cut reads unresolved.
  - The new ten alone, by rule A: 8 of 10, unresolved. The two readings agree, as built.
- **The answer: unresolved, and left so.** Twenty seeds show neither that E's network makes the matched width reliable
  nor that it does not. C4 is neither reworded nor confirmed for this network.
- **Expectation check.** I expected no reliable change (K20 14–16). The count is the top of that range, which the rule
  reads as unresolved, so the word was wrong. 16 was the single likeliest count from stage 277's 8 of 10 (.22). The
  failure rate, 4 of 20, is the low end of the .2–.3 I guessed.

##### Described (no rule)

- **Chance.** 16 of 20 against R8's 6 of 10: Fisher two-sided p = .38 (linear, 16 against 5: p = .12). The halves:
  8 of 10 against 8 of 10, p = 1. The new ten alone: .44–.97.
- **The shared GPU changed nothing visible.** The halves count the same, and the new complete codes read burden's own
  part as stage 277's did (.55–.68 against .58–.69).
- **What the codes keep** (kernel R² of each own part, mean of both views):

  | | brain | ventricle | burden | thickness | temporal | lr | sulcal |
  |---|---|---|---|---|---|---|---|
  | E8 complete (16) | .99 | .94 | .62 | .87 | .95 | .96 | .90 |
  | E8 not complete (4) | .99 | .94 | .11 | .88 | .95 | .96 | .89 |
  | R8 complete (6) | .98 | .86 | .65 | .86 | .92 | .94 | .79 |
  | R8 not complete (4) | .98 | .72 | .41 | .80 | .90 | .86 | .67 |

  - As in stage 277, E reads the larger own parts better and burden's own part no better.
- **How codes fail.** In all four incomplete E8 codes, burden's own part is the weakest. Every other own part reads as
  in the complete codes.
  - Three lack burden's own part entirely: s9 −.01 / .00, s11 −.01 / .02, s17 .03 / .04.
  - One misses narrowly, in FLAIR only: s16 .42 / .36 (the spectrum's last value .42 / .35).
  - R8's four incomplete codes read burden's own part partly (.34–.52), with ventricle (.54–.85) and sulcal (.52–.83)
    weaker too.
- **When burden comes in.** This uses the trainer's `code_volume_r2`, which reads total burden (mean of the two views).
  - Complete E8 codes first reach .75 at 12,000 steps (6 codes), 14,000 (5), 16,000 (2), 18,000 (2) and 20,000 (1).
    The last is s21: .72 at 18,000 and .79 at 20,000. R8's codes reach .75 at 6,000–12,000.
  - s9, s11 and s17 stay at .55–.58 from step 2,000 to the end, about burden's caused share. s16 stays at .57–.58
    from 4,000 to 18,000 steps, then reads .62 at 20,000.
  - So the count sits close to the step budget at both ends. s16 might complete with more steps, and s21 would have
    failed with 2,000 fewer. Not tested.
- **Finding the other view** (stage 250's top-1): E8 test .950 over twenty (the new ten .923–.971), training minus
  test .028. R8: .733 and .073. Incomplete E8 codes find it almost as well (.933–.943; complete .923–.972).
- **InfoNCE and wall time:** 9.1–10.6 at step 50 to .49–.65 at step 20,000, in all twenty. The new runs took
  2.00–2.11 hours each.

##### Unplanned, not read

- **The late training loss picks out the four incomplete codes.** Ranked by training InfoNCE late in training, the four
  incomplete codes are the four highest of the twenty in every late window tried:
  - the step-20,000 window: .606–.648 against .494–.591;
  - the mean over the last 2,000 steps: .627–.668 against .522–.591;
  - the mean over the last 5,000 steps: .663–.716 against .565–.650.
  - It does not hold at mid-training: steps 9,050–11,000 rank them 3, 12, 14 and 17.
  - In a random order, four given codes are the top four in 1 of 4,845 cases. But I looked after the results and
    tried three windows, so this is a lead, not a finding.
  - A plain reason: the neighbour batches group subjects whose codes are alike. Telling them apart then needs what
    the code lacks, so a code without burden's own part keeps a higher loss. In the complete codes the loss keeps
    falling once burden comes in (12,000–20,000 steps).
  - If it holds, the loss is a check that needs no labels: train a few seeds and keep the one with the lowest loss.
    That would bear on C4, which is about training. ~~Neither R8's logs nor other stages' 8-unit runs have been
    looked at for this, so they can test it with a rule written first.~~ (withdrawn 21 Dec 13:03: stage 88 had
    read R8's logs and those of 30 other 8-unit runs for this, with the same last-2,000-step mean; see the amendment
    below.)
- **Limits.** Three changes at once (network, no residual, no prediction term), as in stage 277. E trained on the
  3090, R8 on A100s. Twenty seeds cannot tell a rate of .8 from .9.

##### Amendment (21 Dec 13:03, after the results): the lead in the recipe's logs (described; not a test)

- **Asked.** Offered "Test the late-loss lead on the recipe's ten stored logs, with a rule written first?", the user
  answered "Test it here".
- **Not a test.** Before writing a rule I found stage 88 (27 Nov). Its rule O read the same ten R8 logs, and those of
  30 other 8-unit runs in six more cells, with the same measure: the mean training InfoNCE over the last 2,000 steps,
  against the linear verdicts. Holders had the lower loss in 47 of 59 holder–failure pairs (median gap .016, against
  a seed spread of .027; "unresolved, one pair from contradicted"). And R8's s8, a failure, had the lowest loss of
  all ten. The answer was known in part, so no rule was written.
- **The ranks with the kernel verdicts** (incomplete: s7, s8, s9 and s14). U counts the pairs of one incomplete and
  one complete code in which the incomplete code has the higher loss; "random order" is the share of the 210 ways to
  pick four of ten with at least that U. My parser repeats stage 88's stored means (within .0006).

  | window | ranks of the four incomplete codes (of 10) | U (of 24) | random order |
  |---|---|---|---|
  | step-20,000 window | 1, 2, 5, 10 | 16 | .22 |
  | mean of the last 2,000 steps | 1, 2, 3, 10 | 18 | .11 |
  | mean of the last 5,000 steps | 1, 2, 3, 10 | 18 | .13 |
  | mean of steps 9,050–11,000 | 1, 3, 4, 9 | 17 | .18 |
  | InfoNCE plus the prediction term, last 2,000 | 2, 3, 5, 10 | 14 | .38 |

  - E's twenty, for comparison: U 64 of 64 in the last 2,000 and 5,000 steps (all four incomplete codes on top).
- **Reading (described).** In the recipe the late loss leans the same way, but it does not pick out the failing codes.
  s8 is incomplete (kernel last .28 / .27) and has the lowest late loss of the ten in every late window, so keeping
  the lowest-loss seed would have picked it. The lead is not a general check.
  - It may still hold for E's network. E's failures lack burden's own part entirely, while R8's read it partly (s8 .51
    / .52) and lose some of other own parts (s8: lr .77 / .76, sulcal .71 / .73).
  - Only new E8 seeds, with a rule written first, can test that. None are run.
- The sentence withdrawn above said R8's logs had not been looked at for this. HANDOFF row 284 is corrected with it.
