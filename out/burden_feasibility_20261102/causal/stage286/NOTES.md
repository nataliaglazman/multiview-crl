# Stage 286: the regional codes against the best whole-brain code (rules written 21 Dec 08:32, before any result)

Claimed 21 Dec 08:31 by desktop session a2ff1eda. The user: "can we run a comparison of the regional encoders vs the
general best encoder?" (answered: the best whole-brain encoder from HANDOFF, the same reader on the same synthetic test
subjects, matching widths, a stage of its own with rules first).

## Question

Does a code made of 16 parcel blocks hold the seven factors' own parts as well as the best whole-brain code on the
synthetic main bank, read the same way? And if one reads more, is that only its width?

## Known before these rules

- Stage 275's blocks one by one (reads275, stage 145's C1 readout): local (0 extra entries); g09's block reads
  ventricle .32 and nothing else; burden's own part shows in no block above .10 (g10 .10, lower view); brain,
  thickness, lr and sulcal read .3–.95 in most blocks, temporal .44–.82 in the 6 parcels that show it.
- Stage 277's E10 (E's network at 10 units, seeds 66–75): complete in 10 of 10 by stage 96's kernel rule (`a10.json`);
  described there, ventricle's own part .94, sulcal's .89, burden's .63–.66.
- Nothing of the regional code read whole, and nothing of E's network at 128 units.

## Arms (all on `bank_causal_nofield_fixedpos`, its 1,000 test subjects, each view separately)

- **R (regional):** stage 275's codes, the 16 blocks side by side (128 units a view), seeds 166–170, exported by
  stage 275 (`causal/stage275/inputs/codes_s{seed}.npz`). **R285:** stage 285's codes, read the same way when they
  land, under the same rules, as a second regional arm.
- **G10 (the best whole-brain code):** stage 277's E10 bundles (10 units, seeds 66–75).
- **G128 (whole brain at the regional width):** stage 277's E10 command unchanged but `--content-units 128`
  (stage 267's `warm.py`, sha256 cee2a4d38d02; the scan alone, E's four convolutions, flatten, one linear map; code
  batches of 31; 20,000 steps), seeds 166–170, on the PC (five side by side, after stage 284's runs finish), bundled
  with stage 277's `bundle277.py`. Runs `ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_codebatch_predict0_c128_20k_s{seed}`.

## Reader

Stage 96's kernel readout, unchanged (`causal/stage96/nonlinear_complete.py`: inputs and own parts standardized; RBF
kernel ridge, penalty and width by 3-fold CV inside each of 5 folds). Per code and view: stage 96's two values (the
own-parts spectrum's last value, the ventricle–burden plane's worst direction), and each own part's R² from the same
predictions.

## Rules

- **Rule Q (completeness, the paper's criterion):** a code is complete when both values are at least .40 in both
  views. Per arm: complete in at least 4 of 5 (G10: 9 of 10) **complete**; at most 1 of 5 (G10: 2 of 10) **not
  complete**; otherwise **mixed**.
- **Rule F10 (R against the best whole-brain code):** per own part, each seed's weaker view; Δ = R's median minus
  G10's median.
  - Δ at least .05 and every R seed above every G10 seed: **the regional code reads more**;
  - Δ at most −.05 and every G10 seed above every R seed: **the whole-brain code reads more**;
  - |Δ| below .05: **level**; otherwise **unresolved**.
  - (All 5 above all 10 happens by chance in 1 of 3,003 orderings.)
- **Rule F128 (R against whole brain at its width):** the same against G128 (all 5 above all 5: 1 in 252).
- **The answer, per regional arm:**
  - **"The regional code holds more than the best whole-brain code"** if F10 has at least one "regional reads more"
    and no "whole-brain reads more"; **"…, and not only through its width"** if F128 says the same for at least one
    of those parts, **"only through its width"** if F128 has none of them.
  - **"It holds less"** if F10 has at least one "whole-brain reads more" and no "regional reads more" (parts named).
  - **"Each holds what the other misses"** if F10 has both (parts named); **"level"** if all seven are level;
    otherwise the words as they stand.

## Gates (if one fails, nothing it covers is read)

- **G (the reader):** E10's two values re-read within .01 of stage 277's `a10.json`, with its verdict, in every seed.
- **T (G128 trained):** every run's log ends in DONE after step 20,000 and bundles 1,000 test subjects; a crash is run
  once more. **L:** each run's training InfoNCE at step 20,000 is at most half its step-50 value (stage 222's L1).
- **X (rows):** every code's test rows match the reference bundle's factors (stage 96's `load` checks it).

## Described

- G128 against G10 (the width within the whole-brain network); untrained floors for R (stage 275's untrained exports)
  and G128 (`bundle277.py --untrained`); stage 96's linear reading beside; R285 against R.

## Plain explanations, named first

1. **Width:** 128 units against 10; G128 answers it.
2. **Training:** R trained 40,000 steps on CREATE's A100s with per-parcel batches; G on the PC's 3090 for 20,000.
3. **g09:** stage 275's g09 block barely trained (its 31-neighbour batches, stage 275 post hoc), so R is expected to
   lose ventricle and burden for that reason; R285 tests the repair.
4. **Seeds:** 5 and 10; the rank rule needs every seed on one side.

## Expectation (before any result)

- R: not complete (moderate: burden's own part is in no block). F10: whole-brain reads more on ventricle and burden
  (moderate); level on brain, thickness, lr, sulcal and temporal (low; the regional code may read more through
  curvature). Answer: "it holds less" (moderate).
- G128: complete (high), reading as G10 within .05 (moderate).

## Run

Training on the PC (`train286.sh`: waits for stage 284's training, then five runs side by side, about 1 h 40 min);
scoring `score286.sh` (bundles, the reads one call at a time, `rules286.py` → `run/rules.txt`). Synthetic only.

## Built (21 Dec 08:40)

- `read286.py` (stage 96's readout through its own functions, plus each own part's R² from the same predictions;
  writes the regional chart files), `rules286.py` (gates G, T, L; rules Q, F10, F128; the answer; described items),
  `run286.sh` (train, then score), `test_rules286.py` (4 tests pass: Q's cuts, F's words with the rank condition,
  the answer's words, gate G on the re-read).
- **Gate G checked before any arm was read:** E10's ten codes re-read with `read286.py` equal stage 277's
  `a10.json` to 6.7e-13, every verdict the same (`run/gate_g10.json`).
- **Smoke** (`smoke/`, not read): stage 277's command at 128 units, 40 steps on the PC: exit 0, DONE; `bundle277.py`
  writes the trained and untrained bundles (1,000 rows, 128 units); `read286.py` reads both.
- Regional chart files for stage 275 written (`codes/r275_s*.npz`, `fr275_s*.npz`; rows match the reference
  bundle's factors). Not read yet.
- **Started 08:40:** `run286.sh` (PID in `run.pid`, log `logs/run.log`): waits for stage 284's training,
  trains G128, then scores. R285 is added by running `run286.sh score` again once stage 285's exports exist.

## Early read (added 21 Dec 12:34, before any arm was read; no rule changes)

`early286.sh` (sha256 236f5243976c; its header's "12:45" was written ahead) started 12:33, PID in `early.pid`, log
`logs/early.log`.


- Stage 284's training ran until 12:20, so G128's five runs started four hours late. On the loaded PC they go at
  0.84 s a step (stage 284's five ran at 0.30), so training ends about 17:00, not about 13:10 as planned.
- The arms already on disk are read now, with the same reader and rules: R (stage 275's codes and their untrained
  floor) and G10. `early286.sh`, run after stage 284's scoring, writes `run/reads_early.json` and
  `run/rules_early.txt`. `rules286.py` runs without `--logs`, so G128 and rule F128 are absent there, and an
  answer that needs the width says "width not read".
- `run286.sh`'s score step later reads every arm again into `run/reads.json`. The readout is deterministic, so R's
  and G10's numbers must come back the same (a check, recorded with the full read).

## Early readings (21 Dec 12:40: R against G10; G128 not trained yet)

Read 12:35–12:38 (`logs/reads_early.txt`, `run/reads_early.json`, `run/rules_early.txt`). **Gate G passes**
again: the ten E10 codes come back equal to the 08:33 gate read (difference 0.0) and to `a10.json` within .01, every
verdict the same. **Gate X passes:** every code's test rows matched the reference bundle's factors.

- **Rule Q: R is not complete** (complete in 1 of 5: seed 168 at .46/.50; the other four .12–.36). G10 is complete
  in 10 of 10 (.58–.71). In every R seed, burden's own part sets the limit: the spectrum's last value is within
  .01 of burden's R².
- **Rule F10** (each seed's weaker view; Δ = R's median minus G10's):

  | own part | R, 5 seeds | G10, 10 seeds | Δ | word |
  |---|---|---|---|---|
  | brain | .987–.989 | .983–.989 | +.003 | level |
  | ventricle | .827–.906 | .923–.936 | −.068 | the whole-brain code reads more |
  | burden | .132–.467 | .580–.679 | −.402 | the whole-brain code reads more |
  | thickness | .937–.944 | .841–.880 | +.082 | the regional code reads more |
  | temporal | .947–.955 | .942–.958 | −.000 | level |
  | lr | .963–.967 | .948–.959 | +.010 | level (every R seed above every G10 seed, but Δ under .05) |
  | sulcal | .848–.861 | .851–.899 | −.030 | level |

  The closest separations: ventricle, G10's lowest seed .017 above R's highest; thickness, R's lowest .056 above
  G10's highest.
- **The answer for R (stage 275's codes): each holds what the other misses.** The regional code reads thickness
  more. The best whole-brain code reads ventricle and burden more. Under the rules, these words do not depend on
  G128 (the width clause belongs only to "holds more"). G128 is still needed to say whether thickness's lead is
  only the regional code's 128 units (F128 for thickness, described).
- **Described:**
  - R's untrained floor: complete 0 of 5. Medians: brain .64, lr .66, temporal .20, thickness .16, ventricle .13,
    sulcal .03, burden −.14. Training buys every part.
  - Stage 96's linear reading: R is complete in 1 of 5, G10 in 8 of 10. In 3 of R's 5 seeds (166, 167, 170),
    the linear value is above the kernel value in both views (for example, seed 166 .29/.34 against .23/.26).
    In those three seeds, the kernel readout gets less out of R's 128 units than a linear map does. That may be
    a cost of width for the reader, and G128 meets the same reader at the same width.
- **Against the expectations:**
  - "R not complete" (moderate): it held.
  - "Whole-brain reads more on ventricle and burden" (moderate): it held.
  - "Level on the other five" (low): wrong on thickness, where the regional code reads more.
  - "It holds less" (moderate): wrong, because of thickness.
- **Plain explanations, not tested here:**
  1. **Width.** Thickness changes the cortex in every parcel, so up to 16 blocks each carry a reading of it. G128
     tests whether a whole-brain code at 128 units reads it as well.
  2. **g09.** The ventricle gap (−.07) fits stage 275's under-trained g09 block, which read ventricle at .32 there.
     R285 tests the repair.
  3. **Burden is not only g09.** Stage 275 found burden's own part in no block above .10 (medians; g10's block
     reads .41 in seed 168). The regional code reads .13–.47 only by combining blocks. (Corrected 13:00: this item
     first said the lesion sits in a different parcel in each subject. It does not: the main bank fixes its site,
     in g10 at g09's edge. See the post hoc below.)
  4. **Training.** R trained 40,000 steps on A100s; G10 trained 20,000 on the PC's 3090.
- **Still to come:**
  - G128 (gates T and L, rule F128, G128 against G10): training ends about 17:00, then scoring.
  - R285: added once stage 285's runs land (seed 166 started on CREATE at 12:12; seeds 167–170 wait for GPUs).

## Post hoc: why burden's own part reads low in R (21 Dec 13:00; described, no rule)

The user asked "why is burden so low?".

- **Where the lesion is.** The main bank puts the lesion at a fixed site (`bank.py`, `FIXED_CENTRE` (27, 22, 37);
  it moves only with the anatomy). That site is in parcel g10, 2.2 voxels from g09. A full-size lesion has 171
  voxels in g10 and 32 in g09. Stage 151's step A: burden's own part shows in g09's scans (.56) and g10's (.36),
  and in no other parcel.
- **How big the own part is.** Burden's own part is 29% of burden's variance (corr² in the reference bundle). The
  other 71% follows from ventricle size, its cause. (Ventricle 31%, thickness 31%, temporal 64%, sulcal 66%.)
- **The check** (`posthoc/burden_total.py`, sha256 b67611cc47b8, run 12:52–12:58; `burden_total.txt`, `.json`).
  Stage 96's kernel readout, one target at a time, reads burden's value and its own part. Weaker view:

  | seed | g09 block: value / own | g10 block: value / own | g09 + g10: own | whole code: value / own |
  |---|---|---|---|---|
  | 166 | .69 / −.01 | .70 / .13 | .03 | .78 / .23 |
  | 167 | .65 / −.01 | .59 / −.01 | −.01 | .75 / .13 |
  | 168 | .70 / −.01 | .83 / .42 | .54 | .85 / .47 |
  | 169 | .70 / −.01 | .68 / .19 | .03 | .82 / .36 |
  | 170 | .70 / −.01 | .62 / .02 | .01 | .79 / .24 |
  | E10, 10 seeds | | | | .87–.90 / .58–.67 |

- **Reading.**
  - g09's block reads burden's value at .65–.70 and its own part not at all. It carries the cause (ventricle),
    not the lesion.
  - g10's block is the only one that carries the lesion beyond what the anatomy predicts. It does so well in one
    seed (168, .42), and the whole code follows it seed by seed.
  - The regional code reads burden's value nearly as well as E10 (.75–.85 against .87–.90). The gap is the part
    that only the lesion shows.
  - So burden is low because the two parcels that see the lesion are the regional code's weakest. g09's block did
    not train (stage 275 post hoc), and g10's 8 units learned the lesion in 1 of 5 seeds. The scans hold it (stage
    151), so stage 285's random batches test the first cause.
- **Not explained.** In 4 of 5 seeds, the whole code reads more of the own part than g09 and g10 together (for
  example, seed 170: .24 against .01). Yet no other block reads it alone (all at or below −.02). Perhaps other
  blocks give the cause more precisely, which separating the own part needs. Not checked.

## Considered after the early read: the network (21 Dec 13:45; no rule change)

The user asked whether E's network, which improved on C's, has something to do with it. The plain explanations
above missed this one.

- **R is built from C's network, not E's.** Every parcel encoder (stages 145, 166, 171, 275, 285) is the frozen
  recipe's network: its convolution backbone per view; a TailCode per parcel (averages and tail means over the
  parcel's cells, so position inside the parcel is lost); a BatchNorm gauge; a head shared by the views. The crop
  trainer's loss is InfoNCE alone, with no prediction term, and since stage 275 there is no residual channel. G10
  and G128 are E's network: four convolutions, flatten, one linear map. So R and G10 differ in network as well as
  in splitting the brain. G128 matches width, not network.
- **What C's network needed on the whole brain** (the main bank, stage 50, item 41, 10 units): "Without [the
  residual] burden's own part is 0 in code and backbone alike". Without the prediction term, burden .25. At 24
  units on the drawn bank (stage 49, item 42), again "burden 0 in code and backbone" without the residual. E's
  network reads burden's own part from the scan alone, with neither (stage 277; here .58–.68).
- **The same in the parcels.** Burden's own part, lower view, seeds 166–170:
  - With the residual (stage 171's blocks): g09 .50 .50 .52 .42 .49; g10 .51 .56 .55 .54 .52.
  - Without it (stage 275's): g09 −.00 −.01 −.03 −.01 −.01; g10 .10 −.02 .41 .14 .02.
  - Only the residual changed between the two (the stage 171 residual also carried whole-brain content: stage 271).
- **Stage 251 on ADNI:** E's network, not the loss, carried the autoencoder's anatomy lead over C's (held out,
  own parts +.069).
- **So R's low burden is most simply C's network on the scan alone,** not the regional split. That network is known
  to lose burden without the residual and the prediction term. g09's failed training adds to it. The test is a
  regional code built from E's network (each parcel's masked scan through E's convolutions, flatten and a linear
  map to 8 units), read against R and against E10 and G128. Not built.

## Readings (21 Dec 15:45: the full read, `run/rules.txt`, scored 15:32; R285 waits for stage 285)

- **Gates:** G passes (E10 re-read as in `a10.json`). T passes: G128's five runs reached DONE at step 20,000, and
  all five were bundled with 1,000 test subjects. L passes: InfoNCE fell from 7.5–7.8 to .44–.48. X passes: the
  reader checked the rows.
- **The full read reproduces the early read exactly** for the 20 codes both hold (largest difference 0, verdicts the
  same; `check_early.py`).
- **Rule Q:** G10 complete in 10 of 10, **G128 complete in 5 of 5**, R in 1 of 5 (not complete).
- **Rule F10** is unchanged from the early read: the whole-brain code reads ventricle (−.068) and burden (−.402)
  more; the regional code reads thickness more (+.082); the other four are level.
- **Rule F128 (R against E's network at R's width of 128 units)**, own parts, each seed's weaker view:

  | own part | R − G128 | words |
  |---|---|---|
  | brain | +.002 | level |
  | ventricle | −.065 | the whole-brain code reads more |
  | burden | −.448 | the whole-brain code reads more |
  | thickness | +.056 | the regional code reads more (R .94 in every seed, G128 .87–.89) |
  | temporal | −.005 | level |
  | lr | +.013 | level |
  | sulcal | −.046 | level (just inside .05) |

- **ANSWER (R275): "each holds what the other misses (regional: thickness; whole brain: ventricle, burden)".** At
  matched width F128 gives the same words for all three parts, so neither side's lead is only width. Thickness's
  lead shrinks from .082 to .056, just above the .05 line.
- **Described:**
  - G128 − G10 (medians): burden +.046, thickness +.026, sulcal +.016, the rest within ±.005. Width changes E's
    network little.
  - Untrained floors (medians): G128 reads brain .96, lr .92, temporal .68, ventricle .66, thickness .54, sulcal
    .52, burden −.10; R reads brain .64, lr .66, temporal .20, thickness .16, ventricle .13, sulcal .03, burden −.14.
  - Linear completeness: G10 8 of 10, G128 5 of 5, R 1 of 5.
- **Against the expectations:**
  - R not complete: right (moderate).
  - Whole brain reads more on ventricle and burden: right (moderate).
  - Level on the other five: wrong on thickness (low).
  - "It holds less": wrong (moderate); each holds what the other misses.
  - G128 complete (high) and within .05 of G10 (moderate): both right (largest difference: burden +.046).
- **Plain explanations:**
  1. Width: ruled out for all three parts by F128.
  2. Training (40,000 steps on A100s against 20,000 on the 3090): not tested.
  3. g09: tested by R285, pending.
  4. Seeds: every seed sits on one side in all three parts.
  - Not in the rules but named at 13:45: R is C's network with no residual or prediction term, and G is E's. So this
    compares C's network on 16 parcels with E's network on the whole brain, not region alone. Stage 293 tests the
    network for the two lesion parcels.

## Readings (22 Dec 07:07: R285, stage 285's codes; `run/rules.txt`, scored 07:03)

- **The re-score reproduces the 15:32 read exactly** for the 30 codes both hold (`check_early.py`: largest difference 0,
  verdicts the same). Every other line of the rules is unchanged.
- **Rule Q: R285 is not complete, 0 of 5** (R: 1 of 5). Kernel last value .07–.14, linear 0 of 5.
- **Rule F10:** ventricle −.628, burden −.503 and sulcal −.114, the whole-brain code reads more; thickness +.067, the
  regional code reads more; brain, temporal and lr level.
- **Rule F128:** ventricle −.624, burden −.549 and sulcal −.130, the whole-brain code reads more; thickness +.041, level;
  the rest level.
- **ANSWER (R285): "each holds what the other misses (regional: thickness; whole brain: ventricle, burden, sulcal)".**
- **Described, R285 against R** (medians, weaker view): random batches everywhere make C's regional code worse:
  ventricle .30 for .86, burden .14 for .24, sulcal .77 for .86, temporal .92 for .95, thickness .93 for .94.
- **Unexpected:** the ventricle. Its own part reads .29–.57 from the whole code, though g09's block alone reads it at
  .45–.46 (stage 285's per-block reader).

## Planned check (22 Dec 07:07, before running; described, no rule, no training): `posthoc/g09_swap.py`

(Run 07:07-07:10, right after this was written. The script's header says 07:20, a wrong clock time; it is left as run.)

Two questions about C's network. (1) Is random batching on g09 alone, with 31 neighbours elsewhere, a repair? That is the
mix stage 300 used for E's network, so it is also the batch-matched partner for stage 300's rule FR. (2) Why does R285
read the ventricle below its own g09 block?

- **Codes** (128 units, seeds 166–170 paired by number, both views, the same 1,000 test subjects):
  - R with stage 285's g09 block (**R+g09 random**); R with stage 293's Eg09 block (**R+g09 E**: both networks' random-batch
    g09 in the same surroundings);
  - R285 with stage 275's g09 block (**R285+g09 stalled**);
  - R and R285 as they stand (check: equal to `run/reads.json`).
  - The three g09 blocks alone.
- **Readers:** stage 286's (one penalty and width shared by the seven parts); the per-block reader (`kernel_r2_multi`, its
  own penalty and width per part); a ridge line per part. The first gives completeness.
- **What each outcome means for (2):** if R+g09 random reads the ventricle well, stage 285's g09 block is fine and its
  other 15 blocks (or the reader's trouble with them) lose it. If the per-part reader recovers it from R285, the shared
  setting is the cause, not the code.
- **Expectation:** R+g09 random reads the ventricle near R+g09 E and R (about .8; moderate), burden above R (low), complete
  in 2–4 of 5 (low). For (2), the other 15 blocks (moderate).

### Readings of the check (22 Dec 07:13; `posthoc/g09_swap.txt`, `g09_swap.py` d6163ca3a7bf, 3 min 44 s)

R and R285 re-read equal to `run/reads.json` (difference 0). Stage 286's reader, weaker view, medians of 5 seeds:

| code | ventricle | burden | sulcal | complete (kernel, linear) |
|---|---|---|---|---|
| R (stage 275) | .861 | .242 | .858 | 1 and 1 of 5 |
| R+g09 random (stage 285's g09) | .753 | .410 | .847 | 2 and 0 of 5 |
| R+g09 E (stage 293's Eg09) | .801 | .568 | .848 | 5 and 0 of 5 |
| R285 (random batches everywhere) | .302 | .141 | .775 | 0 and 0 of 5 |
| R285+g09 stalled (stage 275's g09) | .788 | −.048 | .780 | 0 and 0 of 5 |

- **(1) Random batches on g09 alone are a trade, not a repair.** (Withdrawn 07:29: the ventricle's fall was the reader's,
  see below.) Against R: burden up in every seed (+.04 to +.28), ventricle
  down in every seed (−.05 to −.19), the other five within .011. Complete in 2 of 5.
- **E's g09 block alone makes R complete in 5 of 5** (stage 293's swap changed g10 too). Against C's random-batch g09 in the
  same surroundings: burden +.158 with every seed above, ventricle +.048 (up in every pair, ranges overlap).
- **(2) R285's low ventricle needs both changes.** Either alone reads .75–.79: the random-batch g09 with R's other blocks,
  or the stalled g09 with R285's. Together, .30.
- **Corrected here:** the stalled g09 block gives the whole code its best ventricle (.86 in R). The per-block own part (.32
  stalled, .45 random, stage 285's reading at 05:54) is low for the stalled block because that block holds nothing else, and an
  own part is what is left after the other factors are taken away. So "random batches do not help g09's ventricle"
  understates it: for the whole code they hurt it. (The last sentence is withdrawn 07:29: they only leave it curved.)
- Also found: the per-block reader's own parts (stage 151) and stage 286's (`z_own`) are different targets for four factors
  (r .50 brain, .80 ventricle, .85 thickness, .84 temporal; .97–1.00 for burden, sulcal and lr). Never compare a number
  across the two. With stage 286's targets, g09's random-batch block alone reads the ventricle at .50, still above R285's .30.
- **The reader is a suspect.** Alone, the random-batch g09 block reads the ventricle at .50 by kernel and .13 by a straight
  line (stalled: .37 and .36), so random batches leave it curved. One kernel over 128 units reads a curved signal in 8 of
  them poorly. A setting per part already lifts R285 from .30 to .39, R+g09 random from .75 to .81 and R+g09 E from .80 to
  .84, and leaves R at .86. This bears on stage 300's answer; its check is in `causal/stage300/NOTES.md`.

### Corrected by stage 300's reader check (22 Dec 07:29; `causal/stage300/run/reader.txt`)

The same codes with a reader that also has one kernel per block (a setting per part). Weaker view, medians:

| code | ventricle | burden | sulcal | complete |
|---|---|---|---|---|
| R | .902 | .323 | .866 | 1 of 5 |
| R+g09 random | .915 | .443 | .852 | 5 of 5 |
| R+g09 E | .910 | .578 | .853 | 5 of 5 |
| R285 | .821 | .125 | .781 | 0 of 5 |
| E10 / G128 | .930 / .933 | .633 / .713 | .889 / .914 | 10 of 10 / 5 of 5 |

- **(1) becomes: random batches on g09 alone repair C's regional code.** Ventricle and burden are up in every seed pair; the
  most any other part loses is .015. The "trade" was the one-kernel reader failing on a curved block.
- **(2) becomes: R285's code did hold most of the ventricle** (.82, not .30); the one kernel could not get it out. What random
  batches everywhere really cost, against R: burden −.20, sulcal −.08, ventricle −.08.
- **The answers above, in this reader's numbers:** R's ventricle shortfall goes from −.07 to −.03 (level), so R misses only
  burden. R285 still misses ventricle, burden and sulcal. The rules' verdicts stay as written, for the one-kernel reader.
