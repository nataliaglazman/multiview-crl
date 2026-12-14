### Stage 184: does each objective learn the same code from every training seed? Cross-seed stability, autoencoder against contrastive, on the synthetic bank and ADNI (no training; rules written 11 Dec about 13:00, before any of this stage's results on real codes, while its null simulation ran; the user asked "can we check for cross-seed stability in terms of autoencoder vs the contrastive models for the synthetic and adni data")

- **Why.**
  - Two views identify the shared content up to an invertible map. Two seeds of an objective that identifies it
    should therefore learn codes that are invertible functions of each other. How much of one seed's code another
    seed's code predicts is the usual label-free check of this (on real data it is the only one).
  - **Known before these rules** (so the rules are not blind to them):
    - synthetic, stage 141's partner P (pooled over the target's units, old kernel / linear): contrastive .99 / .96
      (8 units), .99 / .92 (10), .97 / .85 (16); autoencoder .97 / .93, .97 / .94, .96 / .94;
    - ADNI at 2 mm, 20 units, stage 182's described cross-seed R² (least squares, training → held-out, mean over
      units): contrastive .74 (pairs .73–.76), autoencoder .93.
  - So the two datasets point opposite ways, and on ADNI the autoencoder's seeds agree more. Before reading that as
    "the contrastive code is less identifiable on ADNI", the plain explanations:
    1. **Seed noise.** Three seeds per arm on ADNI. The simulation below shows how far D moves when both arms are
       drawn the same way (the subject-resampling interval does not see this).
    2. **The readout.** A linear map misses agreement through curves (finding 2: wide contrastive codes spend spare
       units on non-linear functions of the factors). K′ reads both.
    3. **The weighting.** An average over units favours a code whose variance sits in a few directions that every
       seed keeps. The statistic a counts each direction of the target once.
    4. **Reproducible is not content.** On synthetic the autoencoder keeps each view's style (R² .84, stage 123), and
       on ADNI it reads the acquisition (stage 125). Style and scanner are as reproducible as anatomy. On synthetic,
       the truth shows what each code's agreement is made of.
    5. **Width.** ADNI's shared content is wider than 20 units' worth of reliable directions (calibrated width about
       17 and still growing slowly, stages 109–127). A code at about matched width may keep a different part in each
       seed, as matched width does on synthetic (finding 1). Then a wider contrastive code agrees more, and predicts
       every narrow seed.
    6. **Architecture.** On ADNI the autoencoder's encoder is not the contrastive one (stage 157's `train_ae.py`
       against `warm.py`). On synthetic both share the encoder, its starting weights and the seeds (stage 123), so
       part A is the clean comparison of the objectives.
- **The statistic** (`seed_stability.py`; 11 Dec about 12:55).
  - For an ordered pair (seed i, seed j) of one objective, width and resolution, and one view: seed i's code
    predicts seed j's code (the same view) on subjects the readout was not fitted on. Five folds, cross-fitted over
    all subjects, as stage 181 (synthetic: the 1,000 test subjects; ADNI: the bank's 1,552). Seed j's units are
    standardized on the fitting rows.
  - **a(j | i) = 1 − trace(C_y⁻¹ C_r) / k**: the share of seed j's code predicted, with every direction of the code
    counted once (the mean of `panel_check.explained`'s diagonal; C_y the code's covariance, C_r the residuals'
    second moment, k its units). A network's scaling or mixing of its units does not change it.
  - Also kept: the spectrum of `explained` (its last value is seed j's least-reproduced direction), and P, stage
    141's share pooled over the standardized units.
  - Readouts: **K′** (stage 177's ridge-first kernel, stage 181's vectorized form, copied; a test checks it against
    stage 181's to 1e-6) and its ridge stage alone (described).
  - Views read separately, then averaged per pair.
  - **D** for a cell = the median of a over the contrastive pairs minus the median over the autoencoder pairs (K′).
    Its interval: 1,000 resamples of subjects (seed 184), shared by every pair.
- **Part A, synthetic (on the PC).** The main bank's bundles, both objectives on the same encoder and seeds:
  - 8 units: stage 123's autoencoders and stage 76 B's recipe codes, seeds 6–15 (90 ordered pairs each);
  - 10 units: stage 123's autoencoders and stage 97's codes, seeds 66–75 (90 each);
  - 16 units: stage 136's autoencoders and stage 99's codes, seeds 76–80 (20 each).
  - Every bundle is checked to hold the same rows (factors, own parts, factor digest).
- **Part B, ADNI (one CPU-only Run:ai job, with the user's OK).** Seeds 42, 1 and 2 unless stated; all subjects:
  - **2 mm, 20 units (the rule's cell):** stage 131's contrastive codes against stage 157's 2 mm autoencoders.
  - 2 mm, 64 units (described): stage 150's contrastive codes against stage 175's autoencoders. Targets are each
    code's top 20 principal components (fitted on the training subjects, as stages 175 and 181); predictors the
    whole code.
  - 3 mm (described): stage 131's 3 mm contrastive codes cut to their top 14 components, against the 64³
    autoencoders (stage 120's seed 42, stage 148's seeds 1 and 2; 14 units).
  - 1 mm (described): stage 157's contrastive seeds 1 and 2 (two ordered pairs; **seed 42's 1 mm export is not
    read**, as in stage 182, so stage 157's confirmation stays blind) against its 1 mm autoencoders.
  - **Narrow from wide** (described): each 2 mm 20-unit code (both objectives) predicted from each 64-unit code
    (both objectives), against its own objective's other 20-unit seeds. If the narrow contrastive seeds keep
    different parts of a wider shared content, the 64-unit contrastive codes predict them better than they predict
    each other, and better than the 64-unit autoencoders do. Known bias: K′ charges more for 64 predictor columns than
    for 20 (stage 180's simulation: .07–.10 at 710 training subjects; less at 1,242), so this reading understates any
    gain from width.
- **Rule S, per cell** (synthetic 8, 10 and 16 units; ADNI 2 mm 20 units). The **margin** m is the larger of .03 and
  the 95th percentile of |D| over the simulation's null repeats at that cell's n (both arms drawn the same way, the
  cell's number of seeds). Then:
  - |D| < m: **no difference beyond seed noise**;
  - D ≥ m with the interval above 0: **contrastive more stable**;
  - D ≤ −m with the interval below 0: **autoencoder more stable**;
  - otherwise unresolved.
- **Described, not ruled:**
  - each arm's median and range over pairs of a (K′ and ridge), of the last value and of P; D for each of those;
  - stage 141's and stage 182's values beside them (a replica check: P with ridge should sit near stage 182's .74 /
    .93, about .02 apart at most, since the designs differ: cross-fitted ridge against least squares on 1,121);
  - synthetic: each factor's own part read from each code (K′, views averaged; the median and smallest over seeds,
    and the seeds below .40 in a view), the factors each seed loses, and stage 96's complete counts (`a.json` of
    stages 123 and 136);
  - synthetic: what each code holds, a from the true factors, from both views' style (gain, bias, noise; stage
    123's `style_audit` cache) and from both together;
  - ADNI: the 64-unit, 3 mm and 1 mm cells read with rule S's wording, and the narrow-from-wide table.
- **The simulation** (`seed_stability.py simulate`, simulated codes only, `sim.json`). Each simulated seed's code
  (two views, 20 units) is a random well-conditioned map of a shared content plus `own` sources of the seed's own,
  with optional curves (squares and products of the content, weight .3) and unit noise.
  - The null of D at ADNI's n (1,552; three seeds per arm; both arms drawn the same way) at two agreement levels,
    about the contrastive (own 4, curves .3, noise .3) and the autoencoder (own 1, curves .1, noise .1) levels, 16
    repeats each with ridge, one each with K′; and at the synthetic bank's n (1,000; 10 seeds at 10 units and 5 at
    16; own 0), 4 repeats each with ridge. These set the margins.
  - What stable reads with K′ (no seed-specific part: linear maps; curves; curves and noise), the sensitivity of a
    to the seed-specific share (2, 4 and 8 of 20 directions), and the weighting check: the same share in an
    isotropic arm and in an arm whose variance sits on 10 strong directions with its own sources among the weak ones
    (P should differ between them, a should not).
- **Expectation** (written before any result on real codes; low confidence):
  - synthetic: no difference beyond seed noise at 8 and 16 units; contrastive more stable at 10 (both objectives
    reproduce well; the autoencoder's agreement includes style, the contrastive's is content);
  - ADNI 2 mm 20 units: **autoencoder more stable**, the gap narrower than stage 182's (−.19) under K′ and a, about
    −.10;
  - described: on ADNI, the 64-unit contrastive codes agree more on their top 20 than the 20-unit ones do, and they
    predict the narrow contrastive seeds better than those predict each other; 3 mm like 2 mm; at 1 mm the
    contrastive pair agrees least.
- **Run.** Part A on the PC (`seed_stability.py synthetic`, about 20–40 minutes at the current load). Part B is one
  CPU-only Run:ai job (`burden-s184`), reading the exports where they are on the cluster; only `adni.json` and the
  logs (aggregates over subjects) come back, each checked for anything shaped like a subject ID. The rules are read
  on the PC (`seed_stability.py rules`).
- **Built 11 Dec about 12:58** (`causal/stage184/`): `seed_stability.py`, `test_seed_stability.py` (7 tests pass:
  K′ equals stage 181's; a is the mean whitened R² and ignores unit mixing; the resampled a equals the point without
  resampling; pairs, D and its interval on stand-ins; the top components; part B end to end on stand-in exports in
  the cluster's layout, with ADNI-shaped IDs that never reach the output, and the rules end to end).
- **The simulation, read 11 Dec 17:45** (`sim.json`, finished 13:46; `rules_synthetic.txt`).
  - Null of D: 95th percentile of |D| .022 at ADNI's n (34 repeats), .018 at the synthetic n (8), so both margins
    are the floor, **.03**. The subject-resampling interval excluded 0 in 62% of the ADNI null repeats and 38% of
    the synthetic ones: without the margin, identical arms would often "differ".
  - a measures what it should. With 2, 4 or 8 of 20 directions seed-specific it reads .90, .80 and .59. K′ reads
    curved agreement (.97 against ridge's .87–.89) and adds nothing for linear codes (1.00 both). The weighting check
    gives a .795 in both arms, but P .80 against .99: P rewards a code whose strong directions every seed keeps.
- **Part A, synthetic, read 11 Dec 17:45** (`synthetic.json`, finished 13:21). **S: contrastive more stable at
  every width**, D (K′ a) **+.065** [+.061, +.070] at 8 units, **+.091** [+.086, +.095] at 10, **+.150**
  [+.146, +.160] at 16. **The expectation missed at 8 and 16** (it said level there).
  - a, median over 90, 90 and 20 ordered pairs: contrastive .94, .93, .91; autoencoder .88, .84, .76. With ridge
    the gap is wider (+.095, +.147, +.195).
  - Least-reproduced direction (K′): contrastive .81, .82, .70; autoencoder .63, .55, .32.
  - P (variance-weighted, K′) is nearly level, +.018, +.016, +.007, and replicates stage 141 (contrastive .988,
    .985, .969 here against .988, .986, .968; autoencoder .970, .969, .962 against .970, .969, .962). So the
    autoencoder's seeds agree on its strong directions and differ on its weak ones.
  - Post hoc, described (`code_spectra.py`, `code_spectra.txt`): the wider autoencoders leave near-empty directions.
    At 16 units 99% of the autoencoder's variance lies in 9 (raw) or 10 (correlation) directions, and the last four
    hold 0.3%. The contrastive code needs 14 for 99%, and its last four hold 2%. At 10 units: 7–8 against 9. At 8
    units the spectra are alike (6–7 against 7), and the gap is still +.065. So near-empty directions explain part of
    the growth with width, not the gap itself.
  - What the agreement is made of (K′ a from the truth, median over seeds; 8, 10, 16 units): the contrastive code is
    content (.91, .88, .80) and no style (−.02). The autoencoder code is part content (.56, .49, .32), part style
    (.17, .15, .10), with both together .81, .73, .55: what its seeds share includes each view's style.
  - Own parts: every contrastive seed keeps every factor's own part at 10 and 16 units; at 8, three seeds drop
    burden in a view. Every autoencoder seed loses burden (−.01), and ventricle, thickness and sulcal sit below .40.
    Stage 96's complete counts: contrastive 6 of 10, 10 of 10, 5 of 5; autoencoder 0 at every width.
- **Part B, ADNI, read 11 Dec 17:50; recorded 17:55** (`adni.json`; job `burden-s184` 17:43–17:48; `rules.txt`,
  `rules.json`). Neither copied file holds anything shaped like a subject ID. The replica holds: P with ridge is
  .731 / .940 against stage 182's .74 / .93.
  - **S (2 mm, 20 units): autoencoder more stable.** D (K′ a) **−.164** [−.170, −.160]; margin .03. a: contrastive
    .72 (.70–.79, 6 pairs), autoencoder .89 (.87–.91); the ranges do not overlap. The expectation held in direction
    and missed in size (it said about −.10).
  - **Not the readout or the weighting.** With ridge D is −.215, so K′ narrows the gap by .05. With P it is −.144.
  - **Every described cell agrees:**
    - 3 mm, 14 units: −.152 (.77 against .93; expectation held);
    - 1 mm: −.254 (two contrastive pairs, .67 against .92; the contrastive pair agrees least, as expected);
    - 64 units, scored on each code's top 20 directions: −.311 (.65 against .96). The expectation (the wide
      contrastive codes agree more than the 20-unit ones) missed. The wide contrastive code spreads its variance
      more evenly (participation ratio 38 against the autoencoder's 15, stage 185), so its top 20 cover less of it.
  - **Not width.** Narrow from wide: the 20-unit contrastive codes are predicted about equally by another 20-unit seed
    (.724), a 64-unit contrastive code (.733) and a 64-unit autoencoder (.739). The expectation (wide contrastive codes
    hold more of them) missed (+.009). No wider code holds what each seed keeps alone. The 20-unit autoencoder codes:
    from a 64-unit autoencoder .958, from a 64-unit contrastive code .595.
  - **Post hoc, described: how many directions are shared** (`shared_directions.py` 101a16a93939,
    `shared_directions.txt`; from the stored per-direction spectra, K′, views averaged, median over pairs):

    | cell | contrastive: ≥ .5 / ≥ .9 | autoencoder: ≥ .5 / ≥ .9 |
    |---|---|---|
    | ADNI 2 mm, 20 units | 17 / 5 | 19 / 15.5 |
    | ADNI 3 mm, 14 units | 12.5 / 5 | 13.5 / 11.8 |
    | ADNI 1 mm, 20 units | 14.8 / 4 | 19 / 16.5 |
    | synthetic, 8 units | 8 / 7 | 8 / 4.5 |
    | synthetic, 16 units | 16 / 10.5 | 13.5 / 5.5 |

    On ADNI the contrastive seeds share most directions loosely: about 17 of 20 at half or more, but only 5 almost
    exactly. A seed's code is a shared part plus a seed-specific part spread through most directions, not a few spare
    ones. On synthetic the objectives swap places.
  - **Post hoc, described, bears on A3e** (`wide_gap.py` a7782b1d7a0c, `wide_gap.txt`). Stage 181's 2 mm design
    (contrastive seeds 1 and 2 as targets, the other as partner, same view, K′, P) with each 64-unit autoencoder in
    place of the 20-unit seed-42 one: G **+.017, +.023, +.023**, against stage 181's +.133.
    - The partner replicates stage 181: .813 / .787 against .808 / .784.
    - The 64-unit autoencoders predict .77–.79 of the contrastive codes; the 20-unit one .66–.67.
    - With a, G is −.017 to −.008.
    - So at 2 mm, most of A3e's gap is content a 20-unit autoencoder has no room for (stage 181's capacity account),
      not content reconstruction misses. No interval here (points over three seeds). A3e is about 14–20-unit
      autoencoders and mostly 3 mm, where no wide autoencoder exists. CLAIMS.md is not edited here.
- **Reading.**
  - On synthetic, where encoder, seeds and steps are matched, the contrastive seeds agree more, and on content. The
    autoencoder's seeds agree on its strong directions, which include each view's style.
  - On ADNI the autoencoder's seeds agree more at every resolution and width. Seed noise, the readout, the weighting and
    width do not explain it.
  - Not tested here, and already under test elsewhere:
    - the contrastive recipe's shifts and rotations (stages 186, 187 B1);
    - its fixed 20,000 steps against the autoencoders' patience (stage 187 B2);
    - memorised training subjects (stage 188).
  - Also not tested: the encoders differ between the objectives on ADNI but not on synthetic.
- **Files added after the rules:** `code_spectra.py` (5153584d70a1), `shared_directions.py`, `wide_gap.py` (all
  described, post hoc, reading stored results or bundles); `test_seed_stability.py` (884b31b7200c) now has 8 tests
  (the spectra test added 17:47; all pass).
- **Why, 11 Dec 18:15 (after stage 188 was read by e0; described, nothing new run).** Stage 188 found each 2 mm
  contrastive seed's own part memorised (its T1–FLAIR agreement .57–.72 on training subjects, .13–.23 on new ones).
  The training logs show the same from the other side (aggregates, read on the cluster; stage 90's 3 mm log on the PC):
  - 2 mm, 20 units, at step 20,000 (seeds 42, 1, 2): the training InfoNCE loss is .017, .020, .019, on batches of an
    anchor and its 31 nearest subjects in code. Cross-view top-1 among training subjects .88, 1.00, 1.00; among new
    subjects .65, .88, .93. Held-out loss .43–1.10.
  - Seed 42 fell from .875 to .645 on new subjects between steps 16,000 and 20,000 (held-out loss .61 → 1.10), and
    the exported code is the last step's: the contrastive trainer keeps no best checkpoint (`warm.py`: `model.pt` is
    the latest). The autoencoders keep their best validation weights (`train_ae.py`, patience 50).
  - Stage 90's 3 mm seed 1: training loss .025, top-1 1.000 on training subjects and .875 on new ones; held-out
    loss still falling at the end, so stopping on it would not have prevented the memorising there.
  - Synthetic, same recipe and code batches, 2,000 fixed training subjects: the training loss ends at .23
    (`runs/*_c10_20k_a100_s66/report.json`), so the model never separates every training subject.
  - Reading: on 1,121 real subjects, whose scans are each easy to recognise, the encoder drives the matching loss to
    about zero by recognising the training subjects, beyond the anatomy that transfers, and each seed does so its own
    way. Synthetic subjects differ only in seven factors and noise, so there is little to recognise. Not tested:
    which part of the recipe drives it (code batches, the network's size, the steps). The handoff's "code batches
    beat uniform batches" is a synthetic result.
