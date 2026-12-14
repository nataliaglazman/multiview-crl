### Stage 205: does a smaller backbone (N), stronger weight decay (W) or dropout in the head (D) make the 2 mm 20-unit contrastive code memorise less, and its seeds agree more, without costing anatomy? (training; rules written 14 Dec, before this stage's code exists or any of its runs; the user said "can we test: 1, 5,6 and 7 please" to the memorisation options, multiview-crl-b9)

- **Why.**
  - Stage 188: each 2 mm contrastive seed's own part is memorised. The training loss ends near .02, with top-1 .88–1.00
    among the 1,121 training subjects against .65–.93 among new ones (stage 184's log reading).
  - Meehan et al. 2023: memorisation in self-supervised learning grows with the model's size and training length.
  - Tried: uniform batches (189), stronger moves and a softer InfoNCE (196), i-Mix and a linear head (201), a cycling
    temperature (202, running). Not tried: the backbone's size, or ordinary regularisation.
  - The linear head (201) shrank the head, not the backbone, and memorised more.
  - **Known before these rules:** stages 184, 187–189, 193, 196 and 201's results; stage 202 not yet read.
- **Arms.** Stage 131's 2 mm recipe (`bank_n4_96 cold 20000 2000 --pool tail --t1key t1 --real --residual --jitter 3
  --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 1 --content-units 20 --code-batches 500
  --code-neighbours 31 --seed S`) with one change each:
  - **N, a smaller backbone:** `--backbone-scale 0.5`: the conv backbone's hidden and residual channels halved (64 → 32
    and 32 → 16; reference/flags.txt). About a quarter of its weights. TailCode's statistics and the prediction
    target follow the map's 32 channels.
  - **W, stronger weight decay:** AdamW's weight decay 0.1 in place of PyTorch's default 0.01, on every trained
    parameter.
  - **D, dropout in the head:** dropout 0.2 on TailCode's gauged pooled vector and on its head's hidden layer, in
    training only.
  - Seeds 42, 1, 2 per arm; a checkpoint every 2,000 steps (`--keep-checkpoints`); the rules read step 20,000.
  - The trainer is a copy of stage 202's `warm.py` with three flags, off by default. With them off, the copy must
    leave the original's model exactly (checked before submission, as stage 201's `check_copy`).
  - Nine A100 jobs, then one CPU scoring job. Each needs the user's OK.
- **Reference.** C: stage 131's codes, seeds 42, 1, 2 (not retrained).
- **Scoring:** stage 202's `remedies.py` with the arms changed, and its modules and settings unchanged:
  - memorisation: stage 188's own-part drop;
  - seed agreement: stage 184's a, every ordered pair within an arm;
  - anatomy: stage 187's readout, M over the readable measures, whole table and the measures' own parts (k = 5).
- **Gates** (stage 202's): G (C's own-part drops equal stage 188's within .005), A (C's M equals stage 187's c20
  within .002), T (an arm is read only with at least two seeds trained to step 20,000 and exported).
- **Rules, each arm against C** (stage 202's words and margins):
  - **Rule B (memorisation), a rule here:** Δ_B = C's median own-part drop − the arm's, margin .08: memorises less
    (Δ_B ≥ .08), memorises more (Δ_B ≤ −.08), no difference otherwise.
  - **Rule S (seed agreement):** D, margin .03: agree more, agree less, no difference beyond seed noise, unresolved.
  - **Rule A (whole table)** and **Rule F (the measures' own parts):** Δ_A and Δ_F, margins .03 / .01: costs anatomy,
    gains anatomy, level, unresolved.
- **Reading, per arm (fixed before results):**
  - **A remedy:** B memorises less, S agree more, A and F each level or gains.
  - **Less memorisation only:** B memorises less, S not "agree more", A and F each level or gains (i-Mix's pattern).
  - **Costs anatomy:** A or F costs anatomy, whatever B and S read.
  - **No effect:** B no difference, S no difference, A and F level.
  - Anything else is described as it comes.
- **Plain explanations, named before the results:**
  - **Seed noise:** three seeds; the margins come from stages 184, 187 and 188.
  - **Under-training (N):** a smaller network may simply learn less in 20,000 steps. Described: the step-20,000 log
    lines (training and held-out top-1 and loss) and the checkpoints' anatomy.
  - **A weaker push, not a different code (W, D):** if training top-1 falls toward chance, the arm trains less, not
    differently. Described: the same log lines.
- **Described:** rule M on each arm alone; P and the per-direction agreement; anatomy on held-out subjects; the
  autoencoders' a onto each arm; each run's step-20,000 lines.
- **Expectation (before results), low confidence:** N memorises less (Δ_B about +.10) with no gain in agreement and a
  small cost to the own parts; W no effect; D memorises a little less, below the margin.
