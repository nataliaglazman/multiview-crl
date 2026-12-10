# Stage 93: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 3268–3355 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 93: does a higher learning rate speed seed 4's repair? (rules written 30 Nov about 19:45, before any of its runs; the user asked for it)

- **Why.** At 180,000 steps seed 4's last value is .19 / .16. Since 130,000 it has gained only about .005–.01 per
  10,000 steps (stage 86b). The recipe trains at a fixed rate of 1e-4 (AdamW), and no stage has changed it. If the
  repair is a slow drift along a weak but steady push, the step size should set its speed.
- **Start:** stage 86b's final model, the scored 180,000-step point: last .19 / .16, ventricle–burden worst
  .54 / .53. Its weights equal the 180,000-step checkpoint's (all 77 tensors identical).
- **Runs.** Each arm is continued 20,000 steps with stage 86b's flags and seed, `--init-run`, and a checkpoint every
  5,000. The three arms run side by side in one A100 job (`burden-s93-lr`, 5 CPU threads each):
  - L1, the control: 1e-4, the recipe's rate, so the restart alone;
  - L3: 3e-4;
  - L10: 1e-3.
- **Code.** `causal/stage93/warm.py` is the cluster checkout's `warm.py` (3b83c41, sha256 `69506dc9…`, the one
  stages 86 and 86b ran) with two changes:
  - `--lr` replaces the recipe's rate and logs it;
  - the script finds `reference/` in the nearest folder above it.

  On the cluster it runs from the untracked `stage93/` folder through `runai_warm.sh` (`WARM=stage93/warm.py`).
  Without `--lr` it is the same code.
- **Measures.** The last value is the hold rule's: the own-parts spectrum's weakest direction, by the 5-fold ridge
  readout. An arm's level is its last value averaged over the 15,000- and 20,000-step checkpoints.
- **Rules** (both views each):
  - Faster: the arm's level is at least .05 above the control's.
  - Repaired: the arm holds at 15,000 and at 20,000.
  - Costs the held factors: at 20,000 some factor's own R² is more than .05 below its start value, or the
    ventricle–burden worst is under .40.
  - **Verdict:**
    - a higher rate speeds the repair if L3 or L10 is faster at no cost;
    - it speeds it at a cost if the only faster arms cost;
    - it does not speed it if neither L3 nor L10 is at least .02 above the control in both views;
    - otherwise unresolved.
  - Described: the control's own gain (the restart; at 120,000 the restart gave +.05 / +.03 in 10,000 steps), every
    checkpoint, ρ1, and curves.
- **Expectation:**
  - The control gains .01–.04.
  - L3 is faster, at no cost, by .05–.10.
  - L10 is the fastest, +.10 or more and possibly holding, or else it costs a factor.
- **What follows, fixed now:**
  - Faster at no cost: test the fastest such rate on the five failing A100 8-unit codes of stage 76 B (seeds 7, 8,
    9, 14 and 15) from their 20,000-step models. Rules first, and Run:ai only with the user's OK.
  - Not faster: the step size does not limit the repair, and the learning-rate route is dropped.
- **Scoring:** on the PC, as stage 86b's. Each arm's kept checkpoints become pseudo-runs (`causal/stage93/lr_check.py
  points`), then bundles, `pool_check.py detect`, and `lr_check.py summary`. The scoring waits while another runs on
  the PC.
- **Files:** `causal/stage93/` (`warm.py`, `job.sh`, `submit_stage93.sh`, `lr_check.py`, `score_stage93.sh`,
  `wait_and_score.sh`).
- **Smoke test, 30 Nov about 19:46** (PC, the stage's `warm.py`, 200 steps at 1e-3 from the start model; not a
  result):
  - it logs "learning rate 0.001 in place of the recipe's";
  - its step-0 evaluation equals stage 86b's final one (code volume R² +.809 / +.830, GAP +.871 / +.889);
  - the training InfoNCE rose from .07 to about 1.0 within 50 steps, while the evaluated R² held (.84 / .86 at step
    200).
- **Submitted 30 Nov 19:48** as `burden-s93-lr`, at the user's request ("can we run stage 93"). The checks passed:
  the start model is identical on both machines (sha256 `ef6fb84d…`), the tracked `warm.py` is stage 86's, and
  `stage93/job.sh` and `stage93/warm.py` were copied with matching checksums. The watcher (`wait_and_score.sh`, log
  `wait.log`) scores when all three runs log DONE.
- **Read 30 Nov 22:40 (item 77): unresolved by the letter; neither higher rate is faster, so the learning-rate route
  is dropped.** All three runs finished (21:48, 21:48, 22:28) and were scored at 22:38 (`causal/stage93/summary.txt`).

  | arm | 185,000 | 190,000 | 195,000 | 200,000 | level | against the control |
  |---|---|---|---|---|---|---|
  | L1, 1e-4 (the control) | .22 / .22 | .20 / .19 | .21 / .20 | .20 / .22 | .202 / .208 | |
  | L3, 3e-4 | .23 / .23 | .19 / .22 | .21 / .21 | .24 / .26 | .222 / .238 | +.020 / +.030 |
  | L10, 1e-3 | .07 / .06 | .09 / .09 | .08 / .11 | .07 / .12 | .077 / .113 | −.124 / −.096 |

  Last value T1 / FLAIR at each checkpoint (total steps); the start, at 180,000, is .19 / .16. The level is the mean
  over 195,000 and 200,000.

  - **No arm holds at any checkpoint, and neither higher rate is faster** (.05 above the control in both views).
  - **L3 sits between the two lines.** It is .020 / .030 above the control: under the .05 for faster, and at or over
    the .02 below which the rate "does not speed" the repair (T1 by .0003). So the verdict is unresolved. The
    difference is about the scatter between one arm's neighbouring checkpoints (.02–.05). It costs nothing: its
    largest own-part drop is .018 (thickness, T1), and its ventricle–burden worst is .56 / .55 at 200,000.
  - **L10 damages the code.** Its last value falls to .07 / .06 within 5,000 steps and stays at .07–.12. It moves
    capacity between factors (T1 own parts, start → 200,000): temporal .79 → .88, brain .93 → .87, left–right
    .42 → .36. Brain's drop (.061) is a cost by the rule. ρ1 rises from .42 to .59–.68: more of what the views share
    is left outside the code. Its ventricle–burden worst dips to .39 / .39 at 185,000 and recovers to .53 / .52.
  - **The control:** the restart alone adds .03 / .05 within 5,000 steps, then stays at .20–.22; its level is .014 /
    .046 above the start.
  - **Expectation:** the control's gain (.01–.04) right in T1, a little low for FLAIR (.046). L3 faster by .05–.10,
    wrong (.02 / .03). L10 fastest or costing a factor: it costs, and it is the slowest.
  - **What follows, as fixed before:** both higher rates are "not faster", so the learning-rate route is dropped and
    the five failing A100 codes are not retried. The fixed wording, "the step size does not limit the repair", is
    stronger than the data: three times the rate may add .02–.03 per 20,000 steps, within the scatter.
  - **Reading.** A larger step does not turn seed 4's slow repair into a fast one. Three times the rate adds at most a
    little; ten times reshuffles which factors the code keeps and loses ground. With finding 4, the practical fix for
    matched-width failures stays training wide and picking by the cross-seed score.

