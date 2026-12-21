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
