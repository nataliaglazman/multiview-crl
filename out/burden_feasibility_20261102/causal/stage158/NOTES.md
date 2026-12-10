# Stage 158: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 10934–11003 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 158: on ADNI at 2 mm, do the crops separate the measure groups once only the shared atrophy is removed? (no training; rules written 8 Dec 13:58, before any of its code and before any result; stage 156's step A had given 1 piece; the user asked "so what can we do instead to separate them? and is this reading run non-linearly as well?", then said "Yes, do both" to checking the registration and writing rules for the less strict question)

- **Why.** Stage 156's step A gave ANAT 1 piece (VENT, in V and CB) and GEO8 2 (GLOBAL, VENT): by A156 neither
  separates. The crops read the measures well raw (V reads VENT at R² .64, CX reads GLOBAL at .65), but each
  group's own part, the column minus a kernel prediction from all six other groups, is almost all under .10 in every
  crop: atrophy moves the groups together, so little is left once all the others are removed.
- **Registration, checked (8 Dec, before these rules).** The bank's images are rigidly registered to the ICBM152
  linear template (`utils/helpers.py`: NiftyReg `reg_aladin`, `rig_only_flag = True`): no scaling or warping, so
  volume differences are kept in the images. The population crops cover somewhat different tissue in each head.
- **The one change: the own part.** own_k(j) = column j minus its cross-fitted kernel prediction (stage 156's
  `G.residual`) from the first k **shared scores**, not from every other group. The shared scores are the principal
  components of the 37 columns after group balancing (each column divided by the square root of its group's number of
  columns, so each group carries equal variance), fitted on all the subjects (labels only; no image enters).
  - Primary: k = 1. Described: k = 2 and 3, beside stage 156's definition (a ladder of strictness).
  - Everything else is stage 156's, unchanged: its inputs (`adni/stage156/work/inputs.npz`, read only), subjects,
    crops and crop features, the .10 line in both views, signatures, pieces, lattice targets, the gate, the codes,
    step C, M and part D-ADNI with D1–D3.
- **Synthetic control, on the PC, before the job.** The same definition at k = 1 on stage 145's synthetic problem
  (seven single-factor groups, stage 137's four crops). It should give at least 4 pieces. If it gives fewer, the
  definition loses pieces on a case whose truth is known, and A158 on ADNI is described only.
- **Rule A158 (ANAT and GEO8, k = 1):** at least 4 pieces: the crops separate the measure groups; 2 or fewer: they
  do not, and the set ends; 3: unresolved, and the set goes on. GEO16 is described.
- **If a set goes on:** stage 156's gate, B156, R156 (described), step C, M156 and D1–D3 apply unchanged, read as
  B158, M158 and D1–D3-158.
- **Described:** per set, the pieces at k = 1, 2, 3 and at stage 156's definition, and each group's best crop by own
  R² at each k.
- **Expectation** (before any result): ANAT gives 3–5 pieces at k = 1 (confidence low): VENT in V and PV, WMH in
  PV, DGM in DG, MTL perhaps in MT; THICK stays unreadable at 2 mm; GLOBAL becomes mostly head size and may show in
  every crop or in none. The main risk is that what is left after the shared score is mostly measurement noise.
- **Run.** One CPU Run:ai job (`burden-s158`) reading stage 156's cached inputs; only aggregates come back, after
  the subject-ID check. Submission needs the user's OK.
- **Built and the synthetic control read, 8 Dec 14:06.** `causal/stage158/shared_atrophy.py` (the new own part and
  stage 156's pipeline from it), `test_shared_atrophy.py` (5 tests pass), `job_s158.sh`, `submit_s158.sh` (its dry
  run passes every check), `wait_s158.sh`; stage 156's modules pinned sha-identical.
  - **Control: passes.** k = 1: 4 pieces (brain | ventricle | thickness + temporal + lr + sulcal | burden); stage
    145's all-others definition gives 5 (temporal on its own). k = 2: 5 pieces (stage 145's five); k = 3: 6
    (thickness and lr apart, temporal with sulcal). The first shared score carries 0.51 of the balanced
    variance on synthetic.
- **Submitted 8 Dec 14:09 as `burden-s158`** (the user said "Yes, submit"; every copied file checksum-matched;
  Running; `wait_s158.sh` watching, log `causal/stage158/wait.log`).
- **Described, 8 Dec 14:34, before stage 158's result: what drives the shared scores** (the user asked "check which
  measurements drive the shared score"; `causal/stage158/loadings.py`, a 2-core job `burden-s158l` on stage 156's
  cached columns; aggregates only, `loadings.json`). Variance shares .248, .234, .094: **the first two scores are
  nearly tied**, so which comes first is fragile.
  - **Score 1 (.25): lesions, ventricles and thin cortex**, an ageing and small-vessel axis, not mostly hippocampal:
    WMH r = +.86, lateral and inferior-lateral ventricles +.74 to +.78, temporal / parietal / frontal thickness −.67
    / −.58 / −.57, entorhinal thickness −.48, hippocampus −.42 to −.44, ICV +.32. Group shares: WMH .42, VENT .28,
    THICK .18, MTL .08, GLOBAL .02, DGM .01.
  - **Score 2 (.23): brain and head size**: supratentorial −.93, total GM −.91, cortical WM −.83, thalamus −.78,
    ICV −.76, putamen −.70. Group shares: GLOBAL .45, DGM .30, MTL .14.
  - **Score 3 (.09): asymmetry** (ASYM .93).
  - Reading for A158 (k = 1), written before its result: k = 1 removes the ageing axis, which is largely WMH's own
    variation, so WMH may show nowhere; size still ties GLOBAL and DGM. k = 2 (described) removes both axes. Age and
    sex are not in stage 156's cached inputs, so the scores' link to age is not measured here.
- **Read 8 Dec 18:26 (`causal/stage158/rules.txt`, `score.json`; 0 lines shaped like a subject ID). The first watcher
  stopped at 16:06 (no file changed for 90 minutes while the job worked); restarted 18:21, it copied everything back.
  Rule A158 (ANAT): 4 pieces: the regions separate sub-combinations of the measures.**
  - Pieces at k = 1 (unique R², lower view, at the .10 line): GLOBAL + DGM in all seven crops; VENT in V, PV, DG and
    CB (CB .21: the fourth ventricle lies in the cerebellum crop); MTL in MT (.19) and LT (.14); ASYM in V and PV
    (.34, .26). THICK and WMH show nowhere (WMH, as foreseen, goes with the ageing score).
  - Stability: 4 pieces at the .12 line, 5 at .08 (WMH joins); 9 entries lie within .03 of the line.
  - Described: k = 2 gives 3 pieces (VENT | ASYM | WMH), k = 3 gives 2; stage 156 gave 1. GEO8 gives 2 pieces (A158:
    they do not); GEO16 4 (GLOBAL + DGM | VENT | MTL | ASYM).
  - **The gate fails:** at all three ceilings (a)–(c) the read map recovers none of the 4 pieces (coverage .02–.42),
    so no code is read with this set and stage 156's later steps are not run with these pieces.
  - Part D on ADNI (described rule D1): ALL minus SAME on the shared blocks +.026 (seeds +.026, +.014, +.034):
    unresolved. The crops' copies agree more under ALL (first canonical correlation .61–.83) than SAME (.23–.42).
  - Read against stage 161: both find a ventricle block around V, PV and DG; stage 158 places MTL in MT and LT,
    while stage 161 (label-free) finds MT sharing only 2 dimensions with LT, as with every other crop.

