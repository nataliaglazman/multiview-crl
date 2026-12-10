# Stage 116: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 5862–5945 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 116: are the harder banks' codes complete when read non-linearly? (no training; rules written 3 Dec about 15:40, before any of its results; the user asked for it: "yes let's do 1 and 2", step 2 being "re-score the evidence by your completeness criterion")

- **Why.** The user's criterion is consistent completeness, read non-linearly (11:25). The results that show the
  method failing were all read linearly: the drawn bank (0 of 19), the quarter bank (stage 87's 4 of 10, stage 92 A's
  5 of 10) and no code batches (stage 85's 0 of 5). Only the main bank's codes and charts were read non-linearly
  (stages 96–99, 102 K3, 104). This stage reads the harder banks' existing codes with stage 96's kernel readout,
  unchanged.
- **Codes** (existing bundles on the PC; test subjects; no new training):
  - drawn bank, 13 units, seeds 46–55 (stage 85 D13cb);
  - quarter bank, 10 units, seeds 56–65 (stage 87);
  - quarter bank, 11 units, seeds 56–65 (stage 92 A);
  - quarter bank, 8 units, seeds 56–60 (stage 87 S8cb);
  - main bank, 10 units without code batches, seeds 36–40 (stage 85 F10uni);
  - **references:** main bank, 10 units with code batches, seeds 36–40 (stage 85) and 66–75 (stage 97).
- **Readout:** `causal/stage96/nonlinear_complete.py measure`, unchanged. Per code and view it reads two measures,
  the own-parts spectrum's last value and the ventricle–burden plane's worst direction, each by ridge and by kernel
  ridge. **A code is complete when both kernel values are at least .40 in both views** (stage 96's rule).
- **Rule C, per group:**
  - **consistent** if at least 80% of the codes are complete (8 of 10, 4 of 5);
  - **inconsistent** if 60% or fewer (6 of 10, 3 of 5);
  - otherwise unresolved.
- **Described:** every code's kernel and ridge values, and the comparison with each group's linear count.
- **Expectation** (confidence low):
  - the references are consistent (at least 14 of 15);
  - no code batches: 1–3 of 5;
  - quarter 10 and 11 units: 6–9 of 10, higher than read linearly;
  - drawn bank 13 units: 0–3 of 10, since burden's and sulcal's own parts stayed .23–.44 linearly;
  - quarter 8 units: 0–2 of 5.
- **Run:** on the PC, `nice -n 10`, one group at a time, after S14 (the user's step 1).
- **Read 3 Dec 15:46** (`causal/stage116/summary.txt`, per-group `*.json` and `*.txt`; the run took 15:40–15:46).
  Files: `run_stage116.sh` and `summarize.py`.

  | group | complete, kernel | rule C | linear | weakest kernel value per code |
  |---|---|---|---|---|
  | main, 10 units, code batches (references) | 15 of 15 | consistent | 15 of 15 | .58–.66 |
  | main, 10 units, no code batches | 0 of 5 | inconsistent | 0 of 5 | .11–.37 |
  | quarter, 8 units | 0 of 5 | inconsistent | 0 of 5 | .12–.28 |
  | quarter, 10 units | **8 of 10** | **consistent** | 4 of 10 | .27–.60 |
  | quarter, 11 units | 7 of 10 | unresolved | 5 of 10 | .34–.60 |
  | drawn, 13 units | **0 of 10** | inconsistent | 0 of 10 | .07–.34 |

  - **Read non-linearly, the quarter bank is mostly complete at 10–11 units** (15 of 20, against 9 of 20 linearly).
    Its linear failures were largely non-linear encoding, not loss. The two incomplete 10-unit codes (s59, s62) and
    the three 11-unit ones (s56, s62, s65) sit at .34–.42, just under the bar.
  - **The drawn bank is not complete even non-linearly** (0 of 10, weakest values .07–.34). Where the lesion's exact
    position is shared content, it crowds out the weakest own parts. This is the method's real limit, not a readout
    artefact.
  - **Without code batches the main bank's codes are incomplete either way** (0 of 5). Code batches are required.
  - **Expectation:** references, the quarter bank at 10–11 units, the drawn bank and the quarter bank at 8 units
    right. No code batches wrong (0 of 5, not 1–3).
- **Extended 3 Dec about 15:59, before these groups ran,** to finish the table (the user: "yes"). Same readout and
  rule C.
  - Matched width on the main bank, 8 units, seeds 6–15 each:
    - the recipe (`codebatch_predict1_c8`);
    - stage 100's AnInfoNCE;
    - stage 110's plain InfoNCE;
    - stage 111's Euclidean loss, E (`codebatch_predict1_euc`) and EP (`plain_euc`).
  - Stage 79's drawn-bank codes at 12, 14 and 16 units, seeds 42, 3 and 4. With 3 codes, rule C reads 3 of 3
    consistent, 1 or fewer inconsistent, 2 unresolved.
  - **Expectation:**
    - the recipe at 8 units about half complete, as it about half holds;
    - plain InfoNCE 0–2 of 10;
    - AnInfoNCE and Euclidean E near their kernel last-value counts (7 of 10), EP 0 of 10;
    - the drawn bank at 12–16 units 0–1 of 3 per width.
- **Extension read 3 Dec 16:06** (`summary.txt` rewritten; `run_stage116b.sh`; the run took 15:59–16:06).
  - Main bank, 8 units:
    - the recipe 6 of 10, inconsistent (linear 5 of 10; weakest kernel values .07–.67);
    - AnInfoNCE 7 of 10, unresolved (linear 1);
    - plain InfoNCE 0 of 10 (weakest .01–.23);
    - Euclidean E 7 of 10, unresolved (linear 3);
    - Euclidean EP 0 of 10 (weakest −.02 to .11).
  - Drawn bank, 12, 14 and 16 units: 0 of 3 each (weakest .06–.37).
  - Expectation: right in every group.
  - **Reading:**
    - At matched width, completeness depends on the seed even read non-linearly (6–7 of 10 with code batches).
    - Plain batches never give it (0 of 20).
    - The drawn bank fails at every width tried (0 of 19).
- **Checked by a second session at the user's request (recount 3 Dec about 16:08, noted 23:20).** Every group
  recounted from the stored values: same counts and verdicts as `summary.txt`. The fifty 8-unit codes reproduce
  stages 100, 110 and 111's `a.json` to within 1e-12, with no verdict changed. In no group did the ventricle–burden
  direction change a count.
  - **The recipe's ten codes (seeds 6–15) are ten of stage 96 A2's fifteen,** the same files with the same
    verdicts, so they are not evidence beside A2's. All fifteen together are 9 of 15, inconsistent by rule C.

