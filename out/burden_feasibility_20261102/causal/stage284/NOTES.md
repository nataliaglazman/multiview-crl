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
