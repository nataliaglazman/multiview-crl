# Draft entries for HANDOFF.md (26 Nov, written in a parallel session)

Paste into HANDOFF section 10 (and item 65+ in section 7 once stage 80 is read). Written apart from `HANDOFF.md` so
that this session and the one in tmux `claude_2` do not edit the same file at once.

## Status bullets (section 10)

- **Stage 77, interim (described only; the rule waits for `run_pc.sh 77b`).** At 13:17, 10 of 20 runs had finished
  (arm a: seeds 16, 17, 18, 20, 25; arm b: 16, 17, 18, 24, 25), read from their logs on the cluster. At step 20,000,
  warm.py's own evaluation reads every finished code worse than every stage 76 recipe run, failures included:
  ventricle .66–.78 (a) and .56–.71 (b) against .82–.92; lesion volume .69–.81 / .68–.85 (a) and .69–.78 / .71–.81 (b)
  against .83–.90 / .82–.90, T1 / FLAIR; temporal .67–.87 and .74–.83 against .88–.94. The backbone's GAP reads the
  volume worse too (a .86–.90 / .84–.89, b .82–.85 / .84–.88, against .89–.94 / .91–.95), and the GAP bypasses the
  gauge, so the cost reaches the backbone. Likely reason: the term's targets come from a momentum copy of the run's own
  backbone, so a run can lower it by carrying less shared content as well as by explaining more. 77b's ρ1 tells the
  two apart: failing codes with low ρ1 mean the term was lowered by forgetting.
- **Stage 80 (built 26 Nov; rules in `head_refit.py`'s docstring, written before any result; the user asked for it;
  running on the PC from 13:4x, `causal/stage80/run_stage80.sh`, log `causal/stage80/run_stage80.log`).** Fresh heads
  on the frozen recipe's 15 backbones (stage 64's five, stage 76 B's ten; 7 fail, 8 hold), control and suff (stage 77's
  term with frozen targets, weight 1), code batches as the recipe, 20,000 steps on cached frozen features. Scored by
  `pool_check.py detect` (holds and ρ1) and `head_refit.py summary`.
  - Rules: R1 suff holds in ≥ 4 of the 7 failing codes; R2 in ≥ 7 of the 8 holding codes; R3 suff holds in ≥ 2 more
    of the 15 than control. Works if all three pass; fails if suff holds in ≤ 2 of the 7 failing codes.
  - If it works, the method can become "train once; if ρ1 is high, refit the head", one run instead of five.
  - Control's holds are described only: they say whether a fresh head alone repairs, i.e. whether the lottery lives in
    the head's path or the backbone.

## Proposed plan change (for the user to accept or reject)

**Method: the frozen recipe at five seeds, keep the code with the lowest ρ1.**
- Why: no training lever has raised the 8-unit hold rate (stages 60, 62–65, 70, 71, 71a; 77 looks worse in its logs),
  while ρ1 picks holders without labels on runs it never saw: 69 of 69 within-cell pairs at 8 units; among any five of
  stage 76's ten new seeds, the lowest ρ1 held in all 251 subsets that had a holder. At a hold rate of one half, five
  seeds all fail about 3% of the time. Five seeds share one A100 job of about 2 hours (timing, 25 Nov).
- It answers the paper plan's first risk ("half the seeds fail, and no label-free signal picks the ones that hold").
- Use ρ1 only to rank seeds of one recipe on one bank. Never compare recipes by it, and never train on it: a recipe
  may lower it by forgetting (stage 77's logs), which ρ1 cannot see because it reads the run's own backbone.
- Not yet shown: another bank (stage 76's other-bank codes all fail, so nothing to rank; stage 79's 11-unit codes on
  the drawn bank, its matched width, can test it once they finish), and ADNI (within the recipe's seeds, where every
  code leaves some shared content).

## Loose ends from this session (25–26 Nov)

- **Stage 55 ran on 19 Nov** (`causal/stage55/counterfactual{,_rbf}.{json,log}`); section 10 still says "built, not
  run". Individual effects (DR-learner R², image-score task): fixed-bank 10-unit code batches .69–.72, 24-unit recipe
  .42–.49, true factors .92; burden's own part is the hardest modifier in every code.
- **Omission gap (`omission_gap.py`, `causal/omission/`; rules in its docstring, written before results).** What one
  view's pooled features predict about the other view beyond the code. Small (0.4–1.9% of the target's variance),
  largest in the failing 8-unit seeds, and there it carries ventricle's and burden's own parts. It fails its own flag
  rule (2 of 4 cells): a per-view relative of ρ1, weaker than it. Post hoc, its estimate is about 80% noise, so a
  training target built on it (an external suggestion) was not built.
- **Supervisor figures** (`causal/supervisor_20261125/`, `block_tabular.py`): the block as one PC node with tabular
  variables. Block–tabular edge F1 .87–.89 (10-unit code batches and the best 8-unit seed), .70 (24-unit recipe),
  .98 for the true own parts, 0 untrained.
