# Stage 103: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 4049–4095 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 103: does seed 4 repair if trained much longer? (rules written 1 Dec about 17:00, before its run; the user asked for it, "just in case")

- **Why.** Seed 4, a failing 8-unit code, crept from .00 to .19 / .16 by 180,000 steps (stage 86b). At the recipe's
  rate, stage 93's control arm took it to .20 / .22 at 200,000. Since 130,000 it has gained about .005–.01 per
  10,000 steps, and its weakest own part is now mostly left–right asymmetry. This asks whether the creep ends in a
  repair, a plateau, or neither, within 20 times the recipe's length.
- **Start:** stage 93's control arm's final model (`…plus60k_plus20k_lr1e-4_a100_s4`, 200,000 steps at 1e-4).
- **Run.** 200,000 more steps, to 400,000, with stage 93's flags and seed, `--lr 1e-4` (the recipe's rate) and
  `--init-run`.
  - A checkpoint every 10,000 (`--keep-checkpoints`).
  - One Run:ai A100 job, `burden-s103-s4`, through the cluster's `stage93/warm.py` (read-only reuse; sha256 checked
    against `causal/stage93/warm.py`).
  - The run: `…plus60k_plus20k_lr1e-4_plus200k_a100_s4`. About 20–30 hours.
- **Measure:** the hold rule (`pool_check.py detect`) at checkpoints 250k, 300k, 350k and 400k. Others are read only
  if needed to place a crossing. Each is scored on the PC when the other session's PC work is idle.
- **Rules** (both views each):
  - **Repairs:** holds at two consecutive scored checkpoints by 400,000.
  - **Plateau, does not repair:** the last value at 400,000 within .05 of its value at 200,000 (.20 / .22).
  - **Otherwise still creeping:** unresolved, with the rate per 10,000 steps reported.
  - The job may be stopped early once "repairs" is decided. Nothing else stops it early.
- **Expectation:** still creeping, with the last value about .28–.38 at 400,000, from the rate since 130,000.
  Confidence is moderate.
- **Files:** `causal/stage103/job.sh`, `submit.sh`, `wait.sh`.
- **Scored 2 Dec 13:53–13:56 by the paper-outline session**, at the user's request ("Yes, score it"). The owning
  session agreed and ran nothing in parallel.
  - The job ran from 1 Dec 16:34 to 2 Dec 13:22 (about 21 hours) and ended in DONE.
  - `causal/stage103/score.sh` copied the run (88 MB) and its log back.
  - `s103.py points` made pseudo-runs at 250,000–400,000 (stage 93's pattern; the start is stage 93's 1e-4
    control at 200,000), and they were bundled.
  - Then one `pool_check.py detect` call and `s103.py summary`.
- **Read 2 Dec about 13:58 (item 86; `causal/stage103/summary.txt`): plateau, seed 4 does not repair.**
  - It fails at every scored checkpoint.
    - Last value: .20 / .22 at 200,000 and 250,000; .20 / .21 at 300,000 and 350,000; .22 / .22 at 400,000.
    - So +.026 / +.007 over 200,000 steps (+.0013 / +.0004 per 10,000), within .05 in both views.
    - The start re-reads exactly as stage 93 scored it.
  - The ventricle–burden worst direction stays at .53–.57, so what fails is the own-parts spectrum's last value.
    In T1 the left–right own part, where stage 86b found the gap settling, reads .40–.43 throughout. Every other
    own part stays within .03: brain .93 → .91, ventricle .71–.73, burden .57–.59, thickness .74–.75, temporal
    .77 → .75, sulcal .68 → .70.
  - **Expectation** ("still creeping", about .28–.38 at 400,000; confidence moderate): **wrong.** The creep from
    130,000 to 200,000 (about .005–.01 per 10,000) stopped. Over the next 200,000 steps it averaged about a tenth
    of that.
  - **Reading.** Longer training does not repair seed 4. By 200,000 steps (ten times the recipe) its code has
    settled on a failing configuration, and twenty times the recipe leaves it there. Finding 4 now ends in a
    plateau, not a slow creep: of the two failing seeds continued, seed 42 repaired by 60,000 steps; seed 4 crept to
    about .20 and stopped.

