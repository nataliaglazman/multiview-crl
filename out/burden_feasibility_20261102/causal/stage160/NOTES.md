# Stage 160: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 11361–11414 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 160: can crop training learn which crops share which factors, with nothing fixed in advance (Yao et al., ICLR 2024)? (training on crop features, no images; rules written 8 Dec 14:54, before any of its code and before any result; stage 156's step A gave ADNI 1 piece and stage 158 removes a shared score; the user said "i don't think this is the way forward. can you try to identify other approaches to identifying different factors shared by some regions?", "you can look at other paper", then "i like the 2. Crop training with learned sharing version")

- **Why.** Stages 156 and 158 define a factor by what is left of a FreeSurfer group after other groups are removed;
  on ADNI atrophy ties the groups, so little is left. Yao et al. (ICLR 2024, "Multi-View Causal Representation
  Learning with Partial Observability") define a latent by **which views it enters**, allow the latents to be
  causally related, and prove that contrastive learning with one encoder per view and learned selectors recovers the
  content shared by any subset of views (up to a smooth bijection, block-wise). Content private to one view is
  identified only if it is independent of the others. Here the views are the crops (and T1/FLAIR).
- **Model.** One MLP per crop and view (64 → 128 → 128 → K, SiLU; part D's), on the crops' 64 features. K latent
  units in one index space: K = 12 on synthetic, 16 on ADNI. A gate per crop and unit (logit g[c, k], the same in
  both views: a factor's presence is anatomy), a relaxed Bernoulli (binary concrete) whose temperature falls from 1
  to .05 over training; crop c's output is its encoder's output times its gates. After training a gate is on when
  sigmoid(g) > .5.
- **Loss.** For every pair of crops r ≤ s, r's T1 output against s's FLAIR output (and r's FLAIR against s's T1 when
  r ≠ s): InfoNCE with logits = minus the squared Euclidean distance over the units both gates keep (the product of
  the two gate vectors), temperature 1, both directions; averaged over the terms. Plus .01 × the mean gate
  probability (a small cost for keeping a unit). Adam 1e-3, batches of 256, 6,000 steps.
- **Reading.** A **block** is the set of units with the same learned signature (the crops whose gate is on); units
  on in no crop are dropped. A block's recovery of a piece is part D's: the mean kernel R² of the piece's lattice
  targets from the block, per crop copy and view, median over copies.
- **Synthetic (on the PC; stage 145's four crops, stage 137's features; seeds 160–164).** The truth is stage 145's
  pieces: brain (V L T C), ventricle (V L), thickness + lr + sulcal (T C), burden (L), temporal (T).
  - A piece is **found** in a seed when a block has exactly its signature and its recovery is at least half part D's
    fixed-layout ALL median for that piece (brain .77, ventricle .13, thickness + lr + sulcal .40) and at least .05
    above the untrained floor (the same encoders at initialization with the trained gates).
  - **Rule S160 (the three shared pieces):** each found in at least 4 of 5 seeds: learned sharing recovers the
    subset-shared pieces; at most one of the three found in at least 4 of 5: it does not; otherwise unresolved.
  - Burden and temporal (single-crop pieces) are described: Yao et al. identify them only when independent.
  - Described: every seed's signatures and block widths, blocks matching no true piece, and gate certainty (the
    share of gates with sigmoid(g) outside .1–.9).
- **ADNI (Run:ai CPU job, only after S160 and the user's OK).** Stage 156's seven ANAT crops and cached features,
  5-fold cross-fitting over subjects (trained on four folds, the held fold embedded), seeds 160–162. A seed's
  signature set is the signatures on in at least 3 of its 5 folds.
  - A **stable block** is a signature found in at least 2 of the 3 seeds.
  - **Rule A160:** at least 2 stable blocks shared by 2–6 crops (not one crop, not all seven): the regions share
    factors in subsets; none: they do not; one: unresolved.
  - Named afterwards (described): each stable block's kernel R² for each FreeSurfer measure group (stage 156's
    residualized columns) against the untrained floor, and its crops beside Zhang et al.'s (PNAS 2016) three ADNI
    atrophy factors: temporal (MT, LT), subcortical (DG, CB), cortical (CX, LT).
- **Expectation** (before any result): on synthetic brain and thickness are found; ventricle is weak, as in part D
  (.13 there), so S160 is unresolved (confidence low). The main risks are gates that all switch on (one global
  block) or that never settle. On ADNI: a block in all seven crops, and perhaps V + PV and MT + LT.
- **Built, 8 Dec about 14:56, before any synthetic result.** `causal/stage160/learned.py` (trainer, blocks, part D's
  recovery, S160) and `test_learned.py` (5 tests pass, 45 s): stage 156's modules pinned sha-identical; on a toy
  (factor a in A, B, C; b in A, B; c in C) the gates learn a block in all three crops that reads a at R² > .5 and a
  separate A + B block. The synthetic run (5 seeds, the PC, `synthetic/s160.json`, `rules_synthetic.txt`) started
  about 14:57. The ADNI part is not built.
- **Synthetic read, 8 Dec 18:21 (`causal/stage160/rules_synthetic.txt`). Rule S160: it does not.** In every seed the
  gates kept all 12 units on in all four crops (one V L T C block; gates within .1 of 0 or 1 for only 4–23% of
  entries, so they never settled). Brain, the piece in all four crops, is found in 5 of 5 (recovery .76–.77, floor
  .46–.50); ventricle (V L) and thickness + lr + sulcal (T C) are absent in 5 of 5. As the rules say, the ADNI part
  (A160) is not run. A likely cause is that the gate cost (.01) is too small against what InfoNCE gains from every
  unit; trying a larger cost would be a new rule set, written as such.

