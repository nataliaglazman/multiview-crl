# Stage 242: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 242: does ADNI's TwoNN width read wider on training subjects than on held-out ones, and what is the calibrated width on held-out subjects alone? (no training; rules written 16 Dec about 20:30, before any of its ADNI code and before any ADNI result; the user asked to "triple check that our conclusions on ADNI not working in the contrastive model sense is correct", said "Correct them" to HANDOFF finding 9 and CLAIMS A1, then "Write the rules")

- **Why.**
  - Finding 9 and CLAIMS A1 quote stage 150's reading. TwoNN (a nearest-neighbour estimate of a point cloud's
    dimension), calibrated at each code's measured view noise, reads ADNI's shared width at about 15–16 at 2 mm, flat
    from 32 to 1,024 units.
  - Every ADNI TwoNN (stages 107–109, 113, 114, 127, 150) reads the two views' mean code over 1,412 same-visit
    subjects. 1,016 of them are in the network's training split; 396 are held out (validation and test).
  - Stage 188 (11 Dec, after all of these) found that the contrastive codes memorise their training subjects. On the
    2 mm 20-unit code the whole code's T1–FLAIR agreement is .96 among training subjects and .81 among new ones. The
    part of each seed the other seeds do not predict (about 13–14% of its variance: cross-seed share .86–.88) agrees
    between the views at .57–.72 among training subjects and .13–.23 among new ones.
  - Stage 187 applied that measure to stage 150's own 64- and 512-unit codes, the codes read here: own-part drops
    +.57 to +.60 and +.54 to +.62 (the 20-unit code's: +.45 to +.49).
  - Memorised agreement is content both views share, on training subjects only. In the post hoc check
    (`causal/stage150/posthoc150_memo_twonn.py`), a fingerprint of 15% of the code's variance on training rows raises
    the pooled TwoNN by 2–4. The noise ratio stays inside what stage 150 measured, so stage 150's checks could not see
    it. The pooled width may read high.
  - This stage reads training and held-out subjects apart, on the same codes, with nothing else changed.
- **Data** (no training; nothing new on the GPU).
  - **Codes:** stage 150's fifteen 2 mm codes, at 32, 64, 128, 512 and 1,024 units, seeds 42, 1 and 2. They are
    exported in the cluster checkout (`adni/stage150/c{U}/exports/`). The 16-unit width is incomplete and not read.
  - **Subjects:** as stage 150, through stage 107's `adni_purepy.py` unchanged: the 1,412 same-visit subjects.
    Training = the 1,016 in the training split; held out = the 396 in validation and test.
  - **Each view is standardized on the training subjects,** as before. m is the two views' mean per subject, e half
    their difference.
  - **Described:** the 3 mm codes of stages 107, 109, 113, 114 and 127 (16–512 units) through the same route, where
    their exports are on the cluster.
- **Statistics, per code.**
  - T_pool: TwoNN on m over all 1,412 subjects (stage 150's number; gate G).
  - T_ho: TwoNN on m over the 396 held-out subjects.
  - T_tr: the mean TwoNN over 20 random sets of 396 training subjects (seed 242), so both sides are read at the same
    size.
  - **Δ_M = T_tr − T_ho.**
  - The noise ratio (trace of e's covariance over m's) on the same sets: ν_pool, ν_ho, ν_tr.
  - W_ho: T_ho calibrated as stage 150 calibrates, with two changes.
    - The synthetic codes are read on their last 396 subjects (the held-out protocol).
    - They are drawn at the held-out subjects' median measured noise ratio over the three seeds.
    - Everything else is stage 150's: stage 108's generator through stage 113's module, its four bank-like
      (law, sigma) conditions, the dimension grid 7–40 up to the code's width, 10 draws, and the inverse (the median
      over conditions of the linear interpolation).
  - W_pool: stage 150's calibrated pooled width, recomputed (gate C).
  - **Δ_H = W_ho − W_pool,** per seed.
  - **Per width,** each statistic is the median over the three seeds.
- **Gates** (a failure stops the stage before any rule is read).
  - **G:** per code, T_pool and ν_pool equal stage 150's `out/2mm_c{U}_s{S}.json` (to 1e-6), with 1,016 training and
    396 held-out subjects.
  - **C:** the recomputed W_pool equals stage 150's `calibration_s150.json` per seed within .01.
  - **R (the held-out calibration can read a width):** at each width, every held-out curve rises by at least 1.5
    from D = 16 to D = 20 (stage 150's readability check), and every seed's W_ho lies inside its calibrated range.
    It gates rule H only (rule M compares raw TwoNN readings). A width that fails is described only. ~~Rule H needs at
    least 4 of the 5 widths readable; otherwise it is incomplete.~~ [withdrawn 16 Dec 21:05: correction 1] Rule H reads 128, 512 and 1,024 units and
    needs at least 2 of them readable; otherwise it is incomplete. At 32 and 64 units W_ho is described only.
- **Null and power simulation** (`noise242.py`, synthetic only; design written before its results).
  - **Worlds.** Stage 108's generator at ADNI's design: 1,412 subjects, the first 1,016 the training split. Each
    world draws its own subjects (D = 10 or 14 shared latents, one of stage 150's four conditions in turn). The
    subjects are shared by its three seeds and its five widths (32, 64, 128, 512, 1,024), as on ADNI. Each seed and
    width gets its own sine map, and view noise at input ratio .06 (ADNI's 2 mm codes measure .034–.084).
  - **Memorisation.** Each seed may add a fingerprint, independent across seeds, in k directions:
    - one per subject, shared by both views, on training rows;
    - drawn apart in each view on held-out rows;
    - a share phi of the code's variance.
  - **Scenarios:** null (phi 0); phi .05 with k 10; phi .15 with k 3, 10 and 32. Stage 188's own part, about 14% of
    the variance with a whole-code agreement drop of .15, sits between .05 and .15. Twenty worlds per scenario and D.
    Correction 1 adds D = 16: 40 null worlds, and 20 each of phi .05 with k 10 and phi .15 with k 10.
  - **Calibration in the simulation:** tables of clean codes per width, condition, D (7–40) and noise level (.03,
    .06, .10, .15, .22), 4 draws each, read both pooled and held-out. A reading is inverted linearly in noise
    between grid levels. This is cheaper than stage 150's 10 draws at the exact noise; the ADNI read uses stage
    150's.
  - ~~**Margins** (pooled over the five widths and both D, null worlds only):
    m_M = the 95th percentile of the per-width Δ_M; m_H = the 95th percentile of the per-width |Δ_H|.~~ [withdrawn 16 Dec 21:05: correction 1]
  - **Cuts** (correction 1): the 5th and 95th percentiles of S_M and of S_H over the null worlds at D = 14 and 16, the
    true widths nearest ADNI's pooled reading (`noise242.py margins`; values in correction 1).
  - **Described from it:**
    - per-width null spreads;
    - each rule's verdict per world over its five widths (false-call rate under the null, power per scenario);
    - W_ho against the true D under memorisation;
    - the readability rise from D = 16 to 20 per width, pooled and held-out. Stage 150's own 32-unit curves rise
      about 1.1, below its 1.5 bar.
- ~~**Rule M (do training subjects read wider?).** Per width, the median Δ_M over seeds, against the margin m_M: the
  null simulation's one-sided 95th percentile of the per-width median Δ_M. Training reads wider: Δ_M ≥ m_M at 4 or 5
  of the 5 widths. No difference: |Δ_M| < m_M at 4 or 5 of the 5 widths. Held-out reads wider: Δ_M ≤ −m_M at 4 or 5
  of the 5 widths. Otherwise unresolved. Read at all five widths.~~ [withdrawn 16 Dec 21:05: correction 1]
- **Rule M (do training subjects read wider?).** S_M = the median over the five widths of the per-width Δ_M (each the
  median over seeds).
  - **Training reads wider:** S_M at or above the null's 95th percentile (+1.126).
  - **Held-out reads wider:** S_M at or below its 5th percentile (−1.004).
  - Otherwise **not shown.** This does not clear memorisation: a fingerprint in few directions moves Δ_M little (the
    simulation's power is below).
- ~~**Rule H (does the pooled width read high?).** Per width, the median Δ_H over seeds, against the margin m_H: the
  null's 95th percentile of the per-width |Δ_H|. The pooled width reads high: Δ_H ≤ −m_H at 4 or 5 of the 5 widths.
  It stands: |Δ_H| < m_H at 4 or 5 of the 5 widths. It reads low: Δ_H ≥ m_H at 4 or 5 of the 5 widths. Otherwise
  unresolved. Over readable widths only (gate R), with 4 of 4 needed when only 4 are readable.~~ [withdrawn 16 Dec 21:05: correction 1]
- **Rule H (does the pooled width read high?).** S_H = the median of the per-width Δ_H (each the median over seeds)
  over the widths of 128, 512 and 1,024 units that pass gate R, at least 2 of them.
  - **The pooled width reads high:** S_H at or below the null's 5th percentile (−1.072).
  - **It reads low:** S_H at or above its 95th percentile (+2.381).
  - Otherwise **it stands.**
  - Fewer than 2 readable widths: **incomplete**.
- **What follows** (fixed before results; whatever the reading, it goes to the user before finding 9 or A1 changes).
  - ~~M wider, H high: memorised training content inflates the pooled width. Finding 9 and A1 would quote the
    held-out width (W_ho, its range over widths and seeds) as ADNI's width, and the pooled reading as an
    overestimate. M no difference, H stands: the caveat added to finding 9 and A1 on 16 Dec is withdrawn; the pooled
    15–16 stands. M wider, H stands: training subjects read wider, but the calibrated widths agree. The pooled 15–16
    stands, and finding 9 and A1 say the raw readings differ by subject set. M no difference, H high: the held-out
    calibration differs for a reason other than memorisation (set size, the noise model). Described, and A1 quotes
    both.~~ [withdrawn 16 Dec 21:05: correction 1]
  - **H high:** memorisation inflates the pooled width. Finding 9 and A1 would give ADNI's width as the range from
    W_ho to W_pool (medians over 128–1,024 units), not 15–16. In the simulation, memorisation pushes W_pool above
    the true width and W_ho to or below it; with no memorisation both read it.
  - **H stands:** the pooled 15–16 stands. The caveat in finding 9 and A1 narrows to what the simulation cannot
    exclude: a phi .05 fingerprint gives "stands" in 20–25% of worlds and raises W_pool by about 1–2; at phi .15 no
    world gave "stands".
  - **H low:** the held-out calibration reads wider than the pooled one, which memorisation does not do in the
    simulation. Described; finding 9 and A1 keep 15–16 and add the reading.
  - **H incomplete:** W_ho described where readable; finding 9 and A1 unchanged.
  - Rule M is read alongside. "Training reads wider" supports a memorisation reading; "not shown" does not clear it.
  - Anything else is described as it comes.
- **Plain explanations, named before the results.**
  - **Subject sampling:** the held-out set is one sample of 396. The null includes it: each simulated world draws its
    own subjects, shared by its seeds and widths, as on ADNI.
  - **Set size:** both sides are read at 396 subjects.
  - **Composition:** the bank's split is random. A chance difference in, for example, diagnosis mix is part of the
    null's sampling and is not modelled beyond it.
  - **Standardization on training subjects:** if the network spreads new scans differently per unit, held-out m is
    shaped differently. That is part of what memorising means here and is not separated.
  - **The noise model:** held-out subjects' memorised channels become disagreement between the views (ν_ho above
    ν_tr). W_ho is calibrated at the held-out noise, so the calibration counts that disagreement. But it models view
    noise as even across units, and a fingerprint is not even. The simulation reports how far W_ho stays from the
    true width under memorisation (described).
- **Expectation** (before results; confidence low): M **training reads wider** (Δ_M about +1 to +2); H **the pooled
  width reads high** (W_ho about 12–14 at 2 mm). Basis: stage 188's memorisation at 20 units and stage 187's at 64
  and 512 units.
- **Described.**
  - Every code's T_pool, T_ho, T_tr, the three noise ratios, W_ho and W_pool. Levina–Bickel on each set. TwoNN on all
    1,016 training subjects.
  - ν_ho − ν_tr per width: a second memorisation signature (held-out views disagree more).
  - TwoNN on a half and a quarter of the held-out set (stage 107's subset check).
  - The 3 mm codes through the same route.
- **Limits** (before results).
  - One held-out sample of 396. The comparison's error comes from the simulation, not from resampling ADNI.
  - The calibration is synthetic: stage 108's generator with even view noise.
  - TwoNN at 396 subjects is read against curves built at 396, but its spread is larger than at 1,412.
  - 2 mm only in the rules; 3 mm described.
  - Stage 150's codes; no new training.
- **Run and data.**
  - The null simulation (`noise242.py`, synthetic only, on the PC) runs first and sets the cuts, recorded in
    correction 1 before any ADNI read.
  - Then one Run:ai CPU job (`burden-s242`), submitted only with the user's OK after the build. It reads stage 150's
    exports where they are and runs stage 107's route on the two sets.
  - It writes aggregates only (`score.json`, `rules.txt`, logs), each checked for subject IDs before the copy back.
  - The held-out calibration is synthetic and can run on the PC.
  - Files go under `causal/stage242/`.

### Correction 1 (16 Dec about 21:05; after the simulation, before the scorer exists or any ADNI result)

- **What the simulation showed** (`sim/summary.txt` per width, `sim/margins.txt` pooled). Twenty worlds per
  scenario at D = 10 and 14, then 40 null worlds and 20 per memorisation size at D = 16.
  - **Width by width, the rules were weak.** Under the null, the per-width Δ_M has sd .54–.73 at D = 10 and
    .66–1.25 at D = 14. Rule M's "4 of 5 widths" caught a fingerprint of phi .05 or .15 in 3 or 10 directions in
    0–40% of worlds, and phi .15 in 32 directions in 85–95%.
  - **The held-out calibration cannot read 32 or 64 units.** The smallest rise from D = 16 to 20 over conditions
    (4 draws) is below 1.5 at every noise level at 32 units (−.50 to .89), and at noise .10–.22 at 64 units (.63 to
    1.05). At 128–1,024 units it is 1.42–3.45. Memorisation raises the held-out noise ratio from .070 to .098 (phi
    .05) and .153 (phi .15) at D = 14, input .06. So rule H's "4 of 5 widths" would have been incomplete.
  - **Under memorisation W_ho reads at or below the true width and W_pool above it.** With no memorisation both
    read it (table below).
  - **The views' disagreement is the plainest signature.** Δν (median over widths of ν_ho − ν_tr) is .000 under the
    null (sd .001), +.033 at phi .05 and +.091 to +.102 at phi .15, whatever k. Described only: the simulated
    subjects are alike and ADNI's are not, so its null spread on ADNI is unknown.
- **Changes** (each marked where it stands):
  - Rule M reads one statistic, S_M, the median over the five widths. Its verdicts are "training reads wider",
    "held-out reads wider" or "not shown"; there is no "no difference", since it cannot clear memorisation.
  - Rule H reads one statistic, S_H, over 128, 512 and 1,024 units where gate R passes (at least 2).
  - The cuts come from the null at D = 14 and 16, nearest ADNI's pooled 15–16: D = 16 was added with 40 null
    worlds and 20 each of phi .05 and .15 with k 10.
  - The cuts are one-sided, at the null's 5th and 95th percentiles. The first version of this correction took the
    95th percentile of |S_H| (2.381), but the null's S_H is centred at +.38, so "high" would have needed S_H ≤ −2.38,
    about 2.6 null SDs below its centre. At phi .05 that catches 25–30% of worlds, against 75–80% at the 5th
    percentile. Changed at 21:09, before any ADNI read.
  - What follows: if H reads high, the width is given as the range from W_ho to W_pool, not W_ho alone.
- **Cuts** (recorded 16 Dec 21:09, before any ADNI read; null at D = 14 and 16, n 60):
  - S_M: −1.004 and +1.126 (mean +.048, sd .677).
  - S_H: −1.072 and +2.381 (mean +.382, sd 1.059).
- **False calls and power at these cuts** (share of worlds; W_ho and W_pool are means over 128–1,024 units, readable
  worlds). Every row is in `sim/margins.txt`; at D = 10 rule H is mostly incomplete, and ADNI reads about 15.

  | scenario | D | M: training wider | H: high | H: stands | H: incomplete | W_ho | W_pool |
  |---|---|---|---|---|---|---|---|
  | null | 14 | .10 | .05 | .95 | 0 | 13.69 | 13.49 |
  | null | 16 | .03 | .05 | .88 (low .07) | 0 | 15.83 | 15.33 |
  | phi .05, k 10 | 14 | .35 | .80 | .20 | 0 | 13.06 | 14.92 |
  | phi .05, k 10 | 16 | .25 | .75 | .25 | 0 | 15.44 | 17.20 |
  | phi .15, k 3 | 14 | .10 | .45 | 0 | .55 | 12.30 | 14.58 |
  | phi .15, k 10 | 14 | .80 | .70 | 0 | .30 | 12.37 | 16.64 |
  | phi .15, k 10 | 16 | .55 | .90 | 0 | .10 | 14.58 | 19.03 |
  | phi .15, k 32 | 14 | .90 | .70 | 0 | .30 | 12.73 | 18.42 |

- **What this means for the reading.**
  - Rule H is the stage's test. It catches memorisation of stage 188's size in 45–90% of worlds, and "stands"
    excludes phi .15 (no world). Under strong memorisation it is often incomplete, because the held-out noise is
    then too high for the calibration to read.
  - Rule M is weak: 10–35% for few-direction fingerprints. It counts only when it says "training reads wider".
  - In every memorisation scenario the true width lies between W_ho and W_pool, which is why "H high" quotes the
    range.
- **Status:** rules and correction 1 written; cuts recorded; the scorer (stage 107's route on the two subject sets,
  the held-out calibration, gates G, C, R) not built; nothing submitted.

### Build (16 Dec about 21:27; the user: "Build the scorer"; before any submission or ADNI result)

- **Files** (checksums: the first 12 characters of sha256).
  - `score242.py` (c2547a0d71c9), the cluster scorer. It uses the standard library and stage 107's `adni_purepy`
    (imported unchanged). Per code it builds one distance matrix, then reads TwoNN, Levina–Bickel and the noise ratio
    on all subjects, the held-out subjects, 20 training subsets of the held-out size (seed 242) and all training
    subjects, plus held-out halves and quarters. It writes per-code numbers only.
  - `read242.py` (b29a3febd204), the PC reader:
    - gate G against stage 150's `out/2mm_c{U}_s{S}.json`, to 1e-6;
    - gate C: stage 150's `calibrate_group` recomputed, within .01 of `calibration_s150.json`;
    - the held-out calibration (generator seeds [242, 2, units, condition, dimension, draw]) and gate R;
    - rules M and H with correction 1's cuts as constants;
    - the described tables, and the 3 mm codes as raw readings only.
  - `job_s242.sh` (8cc9408d1d1c), `submit_s242.sh` (f43b1c938c62) and `wait_s242.sh` (10f8b423be04), as stage 239's:
    - the job always exits 0 and ends with DONE or FAILED, and checks `score.json` for a subject ID;
    - submit runs read-only checks, copies the two files (checksums checked) and submits one job, 8 CPUs, 16–32 GB;
    - wait copies back `score.json` and the log, each checked for an ID.
  - The job also reads the 3 mm codes of stages 90, 109, 113, 114 and 127 (16–512 units; described).
- **Tests** (`test_score242.py`, 236ea259801e; `test_score242.log` ends "TEST SCORE242 PASSES"):
  - the pooled reading equals stage 107's `AP.code` to 1e-12;
  - the subsets have the held-out size and are drawn as documented;
  - the scorer resumes, and two workers give one worker's numbers;
  - nothing ID-like is written (the stand-in IDs have ADNI's form);
  - a training-only shared fingerprint gives T_tr − T_ho +0.62 and a noise-ratio gap of +0.38 (the signs test the
    two sets are not swapped);
  - gates G and C catch a change of 1e-4 and .02;
  - the rules at and beyond the cuts, and H incomplete with one readable wide width;
  - the cuts equal `noise242.py margins`;
  - a 12-latent held-out code reads 11.52 on a reduced held-out calibration;
  - end to end on a stand-in `score.json`.
- **Build checks.**
  - The job ran on a stand-in cluster tree (scratchpad). It read 17 stand-in codes, noted each missing 3 mm export
    and ended DONE; a rerun refused to overwrite.
  - Gate C at 32 units: stage 150's calibration recomputed on this PC equals `calibration_s150.json` exactly
    (`build_checks/gate_c_c32.log`).
  - Dry run (`run/dry_run.txt`, 21:26):
    - the cluster's `stage107/adni_purepy.py` is the PC's;
    - stage 150's 15 exports, the manifest and the anchor table exist;
    - 18 of 18 3 mm exports exist;
    - no `burden-s242` job, `score.json` or log yet.
- **Timing.** Pure Python: one 1,024-unit code takes about 4.5 minutes on the loaded PC (distances 194 s), so the job
  should take 15–20 minutes on 8 CPUs. Then `read242.py` on the PC takes about 30 minutes (ten synthetic calibrations
  in five processes).
- **After the job** (from the repo root, one report at a time):
  `python out/burden_feasibility_20261102/causal/stage242/read242.py out/burden_feasibility_20261102/causal/stage242/run/score.json --out out/burden_feasibility_20261102/causal/stage242/run/read.json --summary out/burden_feasibility_20261102/causal/stage242/run/summary.txt`
- **Status:** built and dry-run; submitted 16 Dec 21:29 (the user: "Submit the job"; `run/submit.log`): `score242.py` and `job_s242.sh` copied with matching checksums, `burden-s242` running on dgx1-b by 21:31, `wait_s242.sh` watching (PID in `run/wait.pid`); the job ended DONE at 21:32 and `wait_s242.sh` copied back `score.json` and the log at 21:34.

### Reading (16 Dec about 22:00; the job ran 21:29–21:32, the reader 21:35–21:52; rules and cuts as in correction 1)

- **Run.** `burden-s242` read 33 codes (15 at 2 mm, 18 at 3 mm) on 1,412 same-visit subjects, 1,016 training and
  396 held out. `score.json` and the job log came back with no subject ID (`run/`). The reader wrote
  `run/read.json`, `run/summary.txt` and `run/read.log`.
- **Gates.**
  - G passes: every 2 mm code's pooled TwoNN and noise ratio equal stage 150's. The 3 mm pooled readings equal those
    of stages 107, 109, 113, 114 and 127 exactly.
  - C passes: stage 150's pooled calibration is reproduced within .01.
  - R fails at every width.
    - At 32 units the held-out curves do not rise 1.5 from D 16 to 20, as the simulation said.
    - At 64–1,024 units the curves pass, but ADNI's held-out readings fall below the curves' bottom (a 7-latent code)
      in 2 of the four conditions at 64 units and 3–4 at 128–1,024 units, for every seed. Stage 150's inverse is
      then undefined.
    - W_ho reads only at 32 units, seed 2: 10.20, with the curves failing (described).
- **VERDICT M: training reads wider.**
  - S_M is +14.68 (cut +1.126; the null's mean +.05, sd .68).
  - Per width, the median over seeds: +9.43 (32), +13.03 (64), +14.68 (128), +16.35 (512), +15.31 (1,024).
  - The largest S_M in any simulated memorisation world was +3.51 (phi .15, k 32, D 14).
- **VERDICT H: incomplete.** No wide width passes gate R.
- **What follows** (fixed before results): W_ho described where readable; finding 9 and A1 unchanged. The reading
  goes to the user first.
- **Expectation.** It was M wider with Δ_M about +1 to +2, and H high with W_ho about 12–14. M's sign held, but it
  came out about ten times larger. H could not be read.
- **Described.**
  - **Raw TwoNN.**
    - At 128–1,024 units: held-out 14.3–16.4; training subsets of 396, 29.0–32.1; all training subjects,
      30.0–33.3; pooled 18.9–20.9.
    - At 32 and 64 units: held-out 10.3–13.7; training subsets 19.6–27.6.
  - **Levina–Bickel** narrows the gap: held-out 18.6–19.8 against training 23.4–25.5 at 128–1,024 units.
  - **Noise ratio** at 128–1,024 units: held-out .20–.24, training .034–.042, pooled .077–.087. Δν, the median over
    widths, is +.163 (in the simulation the null's sd was .001, and phi .15 gave +.09 to +.10).
  - **Held-out halves** read higher than the whole held-out set at all 15 2 mm codes (+0.7 to +3.3). At 512 units
    seed 42 it goes 15.4, 18.7, 19.0 from the whole set to a half to a quarter.
  - **3 mm** shows the same pattern: T_tr − T_ho is +5.5 at 16 units and rises to +13.6 at 512; Δν is +.03 to +.14.
- **Why H is incomplete: the noise model**, named before results as a plain explanation.
  - Post-hoc synthetic check (`posthoc242_subsets.py` and `.log`): stage 108's generator with the held-out protocol;
    512 units; D 7, 10 and 16; four conditions; two draws.
  - The calibration gives each view even, independent noise. At the held-out ratio .234 that noise lifts the
    held-out reading by 4.5–11.7 over ratio .04, so a 7-latent code reads 14.9–21.3.
  - Halving the held-out set lowers the generator's reading at ratio .234 in 12 of 12 cells (−2.85 to −.01). With no
    noise the changes are mixed (−.82 to +.85).
  - ADNI's held-out readings rise on halves in 15 of 15 2 mm codes and 17 of 18 3 mm codes.
  - Stage 150's pooled readings rise on halves too: 15 of 15 codes, +.30 to +2.41. Stage 107 saw this first: "random
    noise makes TwoNN fall on subsets, and ADNI's does not". Stage 239 found the same for the boxes: the views'
    disagreement is not the references' even noise.
  - So ADNI's view disagreement does not act like the calibration's noise. At the held-out ratio the mismatch puts
    the readings below the calibrated range.
  - This stage does not exclude a held-out width below 7. Nothing else points to one: the FreeSurfer anatomy needs
    8–12 units (stage 105).
- **What it says** (described).
  - New subjects' codes read about half as wide as training subjects' codes, raw, at every width and at both
    resolutions, and their views disagree five times as much. Memorisation of this size is beyond anything the
    simulation drew.
  - The pooled 15–16 is calibrated on a set that is 72% training subjects, with a noise model that ADNI's subset
    readings contradict. Rule H could not test it, so by the rules it stands.
  - Raw, new subjects' codes read about 15 at 396 subjects (about 18 on halves), near the pooled calibrated 15–16.
    Whether that agreement means anything depends on the noise model, which this stage could not fit.
- **Status:** read; finding 9 and A1 unchanged (H incomplete). The reading goes to the user before either changes.
