# Stage 141: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 8315–8442 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 141: does the contrastive code hold information the autoencoder's code lacks? A code-to-code test without labels, on the synthetic bank first, then on ADNI (no training; rules written 7 Dec about 09:00, before its code ran and before any result; the user asked "is there any way to test whether the contrastive model contains any info that the autoencoder misses? Apart from freesurfer readings", then said "Let's do both" and chose "All of it": submit stage 140 and write the rules of this stage and stage 142)

- **Why.**
  - Every ADNI comparison so far reads labels (FreeSurfer, the anchors, plasma markers, simulated confounding), and
    each found parity. A label can only show what it measures.
  - This test needs no labels: it predicts one code from the other. What the contrastive code holds and the
    autoencoder's code cannot predict is information the autoencoder lacks, and the reverse.
  - Seed noise must not count as information, so the yardstick is how much of a code another seed of the same recipe
    predicts.
  - It cannot see a factor both codes miss (multiview-crl-62's caution): it reads only what one code has and the
    other lacks.
- **The statistic.**
  - For a target code Y (one view, its units standardized on the fitting subjects) and a predictor X (the same view),
    P(Y | X) is the share of Y's variance, pooled over its units, that stage 105's kernel readout
    (`adni_anchors.predict`, stage 139's pinned copy) predicts from X on subjects it was not fitted on.
  - The ceiling c(Y) is the median of P(Y | Y′) over Y's partners Y′, other seeds of Y's recipe.
  - **The gap** g(Y, X) = c(Y) − P(Y | X): the reproducible content of Y that X does not hold.
  - The two views are read separately and averaged.
- **Part A, synthetic (on the PC).** Stage 123's bundles: 1,000 subjects, with the rows' identity checked by
  `tabular_benchmark.load_arms`.
  - 8 units: the autoencoders `ae8` and the contrastive codes `c8`, seeds 6–15.
  - 10 units: `ae10` and the method's `p10`, seeds 66–75.
  - 16 units: stage 136's `ae16` and stage 99's `c16`, seeds 76–80.
  - Five fixed folds: each subject is read once, by readouts fitted on the other four folds.
  - Each contrastive code's partners are the next three contrastive seeds of its width (cyclic). Its predictors are
    the autoencoders of its own seed and the next two. The reverse uses the same scheme with the roles swapped.
  - **The known answer.** Stages 123 and 136: the autoencoder misses factors' own parts (burden's at every width) and
    holds style (.86 against .01). With every factor's own part (the bundles' `z_own`) added to the autoencoder's
    code as columns (stage 135's `augment`), the gap must shrink.
- **Rule P, the positive control: does the test see the known gap?** At 10 and 16 units, where the contrastive codes
  are complete:
  - **Sees it** if the median gap (contrastive from autoencoder) is at least .05 at both widths, every contrastive
    seed's gap is above 0, and adding the own parts closes at least half the median gap at both widths.
  - **Blind** if the median gap is below .02 at both widths.
  - Otherwise partly. 8 units is described (about half of its contrastive codes miss a factor).
- **Part B, ADNI** (one CPU job, submitted only with the user's OK):
  - Targets: stage 90 C's 20-unit codes, seeds 42, 1 and 2 (stage 131's 3 mm exports). Each one's partners are the
    other two seeds, each cut to its top 14 principal components (fitted on the training subjects), to match the
    autoencoders' width.
  - Predictors: the 64³ and 16³ autoencoders, 14 units each.
  - Fitted on the training split, read on validation and test (1,121 and 431 subjects). Intervals come from 1,000
    paired bootstrap resamples of the held-out subjects, shared by every pair. G is the median gap over the three
    seeds, for each autoencoder.
- **Rule M, ADNI: does the autoencoder miss contrastive content?** Read only if P sees the known gap; read with a
  caveat if P is partly; not read if P is blind.
  - **It misses some** if G ≥ .05 for both autoencoders, each interval above 0.
  - **It holds it all** if G ≤ .02 for both, each interval's upper end at most .05.
  - Otherwise partly.
- **Described:**
  - the reverse gap (autoencoder content the contrastive code lacks): on synthetic per width; on ADNI with the other
    autoencoder as the partner (a different network, so only an approximate yardstick);
  - P(Y | X) for every pair, and the gap per seed;
  - on synthetic, the gap with burden's own part alone added;
  - on ADNI: the gaps against the full 20-unit partners; the untrained networks, seed 42's twin and the image (64 PCA
    scores) as predictors; the picks (16 and 32 units) and the charts (11, 14 and 24 units) as targets of each
    autoencoder, against the 20-unit seeds' 14 components;
  - ridge beside the kernel.
- **Expectation** (written before any result; confidence low):
  - P sees the gap: median .05–.15 at 10 and 16 units, mostly closed by the own parts. The reverse gap is larger
    (style).
  - M: the autoencoder holds it all (G ≤ .02), as every labelled comparison found. The reverse gap on ADNI is
    positive (the protocol, stage 125).
- **Run.** Part A on the PC (`causal/stage141/`), about 15–30 minutes on 16 cores. Part B is one CPU-only Run:ai job
  (`burden-s141`). Only aggregates come back.

- **Code, 7 Dec about 09:10** (in `causal/stage141/`):
  - `code_to_code.py` (161ddf192cb7): `synthetic` on the PC, `adni` on the cluster, `rules` on the PC. It imports
    stage 139's pinned `adni_anchors.py` (da8b2c4ebbc8), copied in unchanged.
  - `test_code_to_code.py` (46e4e29e240d): 9 tests pass on stand-in codes.
    - The pooled R² and its resamples; `augment` equals stage 135's.
    - A function of x is predicted and noise is not.
    - The tasks never pair a code with itself.
    - Synthetic: an autoencoder missing burden is seen (P "sees it") and closed by the own parts; one holding
      everything is "blind".
    - ADNI: an autoencoder missing a shared factor "misses some", and one holding every factor "holds it all".
    - The rules read M only when P sees the gap.
  - `job_s141.sh` (acbaac72760e), `submit_s141.sh` (cb5bc6f0f860), `wait_s141.sh` (ea809c63ed63), from stage 140's.
- **Part B submitted 7 Dec at 09:52 as `burden-s141`**, after the user said "Yes". Every check passed, and the
  three copies match the PC's.
- **Part A read 7 Dec about 09:21** (`synthetic.json` 5c4280b0ab76, `rules_synthetic.txt` f7d111b34305). It ran
  09:09–09:21 on the PC (16 workers). **P: sees it.**
  - Contrastive codes from other contrastive seeds: .97–.99. The contrastive seeds share almost everything.
  - Contrastive codes from autoencoders, the median gap:
    - 10 units: +.066 (every seed above 0, .040–.112);
    - 16 units: +.150 (.129–.156);
    - 8 units: +.058 (.036–.139), described.
  - Adding every factor's own part to the autoencoder closes 73% (10 units), 77% (16) and 81% (8) of the gap.
  - Burden's own part alone closes only 7–11%: the autoencoder misses several factors' own parts, as stage 136's
    three below .40 said.
  - The reverse, the autoencoder from contrastive codes: gap +.22–.23 at every width (the style it keeps).
  - Ridge gaps are larger, +.12 to +.19.
  - **Expectation** (gap .05–.15, mostly closed by the own parts, the reverse larger): right.
  - **Reading.** The code-to-code test sees what the labelled readouts saw on the synthetic bank: the autoencoder
    lacks 7–15% of the contrastive code's reproducible content, most of it the factors' own parts. On ADNI, M is now
    readable.

- **Part B read 7 Dec about 10:02.** The job ran 09:56–09:58 and was not preempted. `score.json` (0f8d89b8ab7b),
  `rules.txt` (eb891fa3f0b1) and `rules.json` (01463d5ca557) are in `causal/stage141/`, with nothing shaped like a
  subject ID. **M: the autoencoder misses some of the contrastive content.** 1,121 training and 431 held-out
  subjects.
  - **Rule M** (P sees the known gap, so M is read):
    - The ceilings: each 20-unit seed from the other seeds cut to 14 components reads .76, .76 and .82.
    - From the 64³ autoencoder, .65, .62 and .67: G +.140 [+.125, +.154].
    - From the 16³ autoencoder, .67, .66 and .70: G +.103 [+.092, +.114].
    - Every seed's gap is +.09 to +.15. Ridge G is +.27 and +.28.
  - **Described:**
    - Against the full 20-unit partners (ceilings .81–.85), G is +.201 and +.169.
    - Other predictors' G: the untrained autoencoders +.62 and +.50, seed 42's twin +.63, the image's 64 PCA scores
      +.080 [+.068, +.093]. The image summary predicts .68 of seed 42's code, a little more than the autoencoders.
    - The picks and charts as targets, each autoencoder's gap against the 20-unit seeds' 14 components:
      - c16 s2 +.106 and +.088; c32 s1 +.098 and +.090;
      - chart u11 +.082 and +.076; chart u14 +.080 and +.055; chart u24 +.070 and +.057;
      - every interval above 0.
    - The reverse: the 64³ autoencoder from the 16³ reads .85, from the contrastive codes .50–.53; the 16³ from the
      64³ .92, from the contrastive codes .64–.67. The autoencoders share much that no contrastive code holds (the
      protocol and intensity style, as stage 125 found).
  - **Expectation** (M "holds it all", G ≤ .02): **wrong.** The autoencoders miss about as much of ADNI's contrastive
    content (10–14%) as they miss on the synthetic bank (7–15%), where the missing part is the factors' own parts.
  - **Reading.**
    - This is the first sign on real data that the contrastive code holds reproducible content the autoencoder
      lacks. Reproducible means another seed of the recipe predicts it.
    - What it is remains unknown. No FreeSurfer measure shows it: the whole table and its own parts are at parity
      (stages 138 and 139). Stage 142 finds it adds nothing on average to the clinical targets.
    - It may be anatomy no label measures, or nuisance both scans of a session share (positioning, registration,
      session-level contrast). A code trained to agree across views keeps shared nuisance as readily as shared
      anatomy.
    - Naming it needs another stage. The code-to-code test cannot see a factor both codes miss.

