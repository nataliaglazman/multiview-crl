# Stage 244: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 244: what is ADNI's T1–FLAIR disagreement on held-out subjects? Does it raise TwoNN as the calibrations' even noise does, does it use fewer directions, and is it tied to the person? (no training; rules written 17 Dec about 08:30, before any of its ADNI code and before any of its ADNI results; the user asked "would fixing memorisation help this issue?", then "okay how do we measure that then?", then "Write the rules")

- **Why.**
  - **TwoNN** estimates a point cloud's dimension from each point's two nearest neighbours. ADNI's widths are TwoNN
    on m, the two views' mean code per subject. **e** is half the views' difference, the **disagreement**. The
    **noise ratio** ν is the trace of e's covariance over m's.
  - Stages 114, 150 and 242 calibrate TwoNN with stage 108's generator. It gives each view its own **even noise**:
    noise spread evenly over all the code's units, drawn independently per view and per subject, the two views
    alike, scaled to the code's measured ν. That noise raises TwoNN, so the calibration lowers the reading.
  - Stage 242 read the 396 held-out subjects alone. Their views disagree five times as much as the training
    subjects' (ν .20–.24 against .034–.042 at 128–1,024 units). Their raw TwoNN is 14.3–16.4. At their own ν even
    noise lifts a 7-latent code above that, so no calibrated width could be read (rule H incomplete).
  - Post hoc, stage 242 found that ADNI's disagreement does not behave like even noise in one respect: halving the
    set lowers the generator's reading at ν .234 (12 of 12 cells) but raises ADNI's (15 of 15 held-out codes, and 15
    of 15 of stage 150's pooled readings). Stage 107 saw the rise first ("random noise makes TwoNN fall on subsets,
    and ADNI's does not"). Stage 239 found the same mismatch on the boxes' codes.
  - If the disagreement does not raise TwoNN as even noise does, every calibration at measured view noise counts
    something as noise that is not, and stage 150's 15–16 and stage 242's out-of-range readings rest on that.
  - This stage looks at the disagreement itself, on the held-out subjects, with three checks. The cuts come from the
    calibrations' own even noise, simulated at ADNI's design and noise ratios.
- **Data** (no training; nothing new on the GPU).
  - **Codes:** stage 150's fifteen 2 mm codes, 32, 64, 128, 512 and 1,024 units, seeds 42, 1 and 2, exported in the
    cluster checkout (`adni/stage150/c{U}/exports/`).
  - **Subjects and route:** stage 107's `adni_purepy.py` unchanged, as in stage 242: 1,412 same-visit subjects, 1,016
    in the training split, 396 held out (validation and test). Each view is standardized on the training subjects.
  - **The two views:** x_1 = m + e and x_2 = m − e, in the export's order (view 1 T1, view 2 FLAIR; the build
    confirms the order).
  - **Everything is read on the 396 held-out subjects** unless said otherwise.
- **Statistics, per code** (held-out subjects).
  - **Δ_V, the single-view excess:** the larger of TwoNN(x_1) and TwoNN(x_2), minus TwoNN(m).
    - Under even noise each view carries twice the independent noise of m, so a single view reads higher.
    - If the disagreement is a smooth function of the person, each view is as smooth as m and reads about the same.
      Content only one view has (for example lesions FLAIR shows and T1 barely does) makes that view read at most
      what m reads.
    - The larger view is used, not the mean, because the noisier view always carries at least twice m's
      independent noise, even when one view is noisier than the other.
  - **ρ_P, the directions share:** PR(e) over PR_E. The **participation ratio** PR of a covariance is (trace)² over
    the trace of its square: the number of directions its variance effectively spreads over. PR_E is the median
    PR(e) of the even-noise worlds at that width (below). Even noise gives about 1; disagreement in few directions
    gives much less.
  - **R_N, the neighbour agreement:** for each subject, predict e by the mean e of its 10 nearest subjects in m
    (Euclidean). R_N = 1 − (the squared errors' sum) / (the sum of squares of e about its mean). Even noise is
    independent of m, so R_N is about −.1. If subjects close in m disagree alike, R_N is above 0.
  - **Per width,** each statistic is the median over the three seeds. **Pooled:** S_V, S_P and S_N are the medians
    over the five widths.
- **Gates** (a failure stops the stage before any rule is read).
  - **G:** per code, TwoNN(m) and ν on the held-out subjects equal stage 242's `run/score.json` (to 1e-6), with
    1,016 training and 396 held-out subjects.
  - **P (power, from the simulation, read before any ADNI result):**
    - rule 1 needs power of at least .80 against the smooth worlds at D 10 and at D 16, and a false "not even noise"
      rate of at most .10 in the uneven-view worlds;
    - rule 2 needs power of at least .80 against the few-direction worlds at D 10 and 16;
    - ~~rule 3 needs power of at least .80 against the smooth worlds at D 10 and 16.~~ [withdrawn 17 Dec 08:26: correction 1]
    - rule 3 needs power of at least .80 against the smooth worlds at D 10 and 16, and false "tied" rates of at
      most .10 in the uneven-view and few-direction worlds (correction 1).
    - A rule that fails its gate is described only, recorded before the ADNI read.
- **Simulation** (`noise244.py`, synthetic only, on the PC; design written before its results).
  - **Design as ADNI's:** stage 108's generator through stage 113's module, 1,412 subjects, the first 1,016 the
    training split, each view standardized on them, everything read on the last 396. Each world draws its subjects
    once (D shared latents, one of stage 150's four bank-like conditions in turn); its three seeds and five widths
    share them. Each seed and width gets its own sine map and its own disagreement.
  - ~~**The disagreement's size** at each width is ADNI's held-out median ν over seeds from stage 242 (32: .087, 64:
    .166, 128: .203, 512: .234, 1,024: .218), set before standardizing as stage 108's generator sets it.~~ [changed 17 Dec 08:18, before any simulation or ADNI result: the self-check found that this sizing gives a measured ν above the one asked for (.248 for .20 at 128 units), so the worlds would carry more disagreement than ADNI's codes, which makes "not even noise" easier to reach]
  - **The disagreement's size** at each width: each code's disagreement is rescaled until the held-out subjects'
    measured ν (after standardizing on the training subjects, as stage 107 measures it) equals ADNI's held-out
    median over seeds from stage 242 (32: .087, 64: .166, 128: .203, 512: .234, 1,024: .218), to 5e-4. Every world
    type has the same measured size.
  - **Worlds:**
    - **E, even noise** (the calibrations' model): D 5, 7, 10 and 16, 40 worlds each (10 per condition). The null
      for every rule.
    - **U, uneven views:** even noise, one view with three times the other's variance. Still noise.
    - **F, few directions:** independent noise in each view, confined to 10 random directions. Memorisation's
      leftovers on new subjects would look like this.
    - **S, smooth:** no noise; each view adds its own sine map of the same latents (its own features and phases).
      The disagreement is a smooth function of the person.
    - **H, half:** half of e's variance from E's noise, half from S's maps.
    - U, F, S and H: D 10 and 16, 20 worlds each.
  - **Cuts:** the 5th or 95th percentile of each pooled statistic over the 160 E worlds (D pooled). The false-call
    rate is reported per D. If any D's exceeds .10, that rule's cut moves to the most conservative per-D percentile.
    Recorded below before any ADNI read.
  - **Described from it:** each world type's pooled statistics, its realized ν, and each rule's verdict share per
    world type and D; the described statistics' nulls (below).
- **Rule 1 (does the disagreement raise TwoNN as much as even noise does?).**
  - **Not even noise:** S_V at or below the E worlds' 5th percentile.
  - **More than even noise:** S_V at or above their 95th percentile.
  - Otherwise **as even noise.**
- **Rule 2 (does it use fewer directions than even noise?).**
  - **Fewer directions:** S_P at or below the E worlds' 5th percentile.
  - Otherwise **as spread as even noise.**
- **Rule 3 (is it tied to the person?).**
  - ~~**Tied to the person:** S_N at or above the E worlds' 95th percentile. Subjects close in the mean code disagree
    alike.~~ [withdrawn 17 Dec 08:26: correction 1]
  - **Tied to the person:** S_N at or above 0: a subject's 10 nearest subjects in m predict its disagreement better
    than the average disagreement does (correction 1).
  - Otherwise **not shown.**
- **What follows** (fixed before results; whatever the reading, it goes to the user before finding 9 or A1 changes).
  - **Rule 1 "not even noise":** the calibrations at measured view noise (stages 114, 150, 242) count disagreement
    that does not raise TwoNN as if it did.
    - Described here: **W_0**, the held-out readings calibrated with no view noise (stage 242's held-out protocol,
      stage 150's generator, conditions, dimensions 7–40 and 10 draws, noise 0), and **W_pool,0**, stage 150's pooled
      readings calibrated the same way. These are the widths if the disagreement adds nothing. Where S_V falls among
      the E, H and S worlds says how much of it acts like noise.
    - The proposal to the user would give ADNI's held-out width as W_0 beside the raw TwoNN, and say that the
      calibration at measured view noise does not fit ADNI's codes.
  - **Rule 1 "as even noise" or "more than even noise":** the calibrations' model is not contradicted by this test.
    Stage 242's out-of-range readings then point to a held-out width below 7 under that model, or to the subset rise
    the model also misses. Described; finding 9 and A1 unchanged.
  - **Rules 2 and 3 are read alongside.**
    - "Fewer directions" with rule 1 "as even noise": noise in few directions. A calibration with noise in ADNI's
      measured directions would be the next step (not this stage).
    - "Tied to the person": the disagreement follows position in the mean code, so it is part of each person's
      content, which a calibration should not count as noise.
  - Anything else is described as it comes.
- **Plain explanations, named before the results.**
  - **A gain difference between the views:** if one view's code spreads more on new subjects, e holds a copy of m's
    own variation. Rule 3 then sees it, and PR falls. Described: the share of e's variance a per-unit slope on m
    explains (e_u ≈ b_u m_u), against the E worlds.
  - **Content only one view has:** it lowers Δ_V (rule 1 "not even noise"), correctly, since it is content.
    Described: TwoNN of each view apart.
  - **Memorisation's leftovers:** the directions the network uses for training subjects' own parts may carry
    unmatched values on new subjects, noise in few directions (world F): rule 2 "fewer directions", rule 3 "not
    shown".
  - **Scan quality per person** (motion, artefacts): random across people, so noise-like for rules 1 and 3, but the
    same people would disagree most in every seed. Described: the Spearman correlation of each subject's disagreement
    size (the length of e) between seed pairs, against the E worlds.
  - **Set size and standardization:** the same 396 subjects and the same standardization as stage 242, and the same
    protocol in the simulation.
- **Expectation** (before results; confidence low): rule 1 **not even noise** (Δ_V near the S worlds'), rule 2
  **fewer directions**, rule 3 **tied to the person**. Basis: stage 242's held-out readings below the calibration and
  their rise on halves, stage 107's subset check, stage 239's box curves.
- **Described.**
  - Per code: TwoNN of x_1, x_2, m and e; PR(e) and PR(m); the number of e's principal components that hold 90% of
    its variance; R_N with 5 and 20 neighbours; the gain share; the cross-seed size correlation per seed pair.
  - The same on five random sets of 396 training subjects (seed 244), whose views agree (ν about .04).
  - W_0 and W_pool,0 (above), whatever rule 1 says.
  - R_N on the disagreement with each unit's slope on m removed (e_u − b_u m_u), for the gain explanation
    (correction 1).
  - **The calibrations' sizing** (`noise244.py convention`, `sim/convention.txt`; synthetic, run 17 Dec 08:18 before
    any of this stage's results). Stages 150 and 242 set stage 108's generator to the measured ν before
    standardizing. The synthetic codes then measure more: at the two sigma .75 conditions .11–.12 for .087 (32
    units) and .25–.28 for .20–.23 (128–1,024 units). Under the sigma 1.5 conditions the gap is small. At matched
    size the 7-latent held-out readings fall by up to 3 (512 units: 18.2 / 16.2 / 20.6 / 16.4 over the four
    conditions, against 21.1 / 16.7 / 23.3 / 16.5). ADNI's held-out readings (14.3–16.4 at 128–1,024 units) still
    sit below the 7-latent reading in 3 or 4 of the 4 conditions, so stage 242's reading of rule H stands either
    way. Stage 150's pooled curves were drawn with the same sizing, so its calibration assumed somewhat more noise
    than its codes measure, which lowers a calibrated width. Not corrected here: described for the user.
- **Limits** (before results).
  - With two views per subject, how much of the disagreement sits in m cannot be measured directly. Rule 1 reads it
    through the single views, which carry twice the independent part.
  - The alternative worlds are simple shapes. ADNI's disagreement may be a mix; H is one mix.
  - One held-out sample of 396. The error comes from the simulation, not from resampling ADNI.
  - Stage 150's codes, 2 mm only, no new training.
- **Run and data.**
  - The simulation runs first and sets the cuts; gate P is read from it. Both are recorded below before any ADNI
    read.
  - Then the scorer: one Run:ai CPU job (`burden-s244`), submitted only with the user's OK after the build. It runs
    stage 107's route on stage 150's 15 exports and writes aggregates only (`score.json` and the log), each checked
    for a subject ID before the copy back.
  - The reader runs on the PC; W_0's noise-free curves are synthetic.
  - Files go under `causal/stage244/` (PC) and `adni/stage244/` (cluster).
- **Status:** see the end of the Build section (it replaces correction 1's status line).

### Correction 1 (17 Dec about 08:26; after the simulation, before the scorer exists or any ADNI result)

- **What the simulation showed** (`sim/cuts.txt`; `sim/run_sim.sh`, 08:18–08:24; 160 E worlds, 20 per D for each
  other type; every world's measured held-out ν matched ADNI's to 5e-4).
  - Rules 1 and 2 behave as intended. Every E world's false-call rate per D is at most .10.
  - **Rule 3's cut was fragile.** Under independent noise, the neighbour agreement sits within .003 of −.1 in every
    world, so the E worlds' 95th percentile was −.101. Any small departure crosses it: the uneven-view worlds read
    "tied" in 100% of worlds and the few-direction worlds in 30–55%, though neither ties the disagreement to the
    person. Under every noise world (E, U, F) S_N stays below −.079; under the smooth and half worlds it stays above
    +.05.
- **Changes** (each marked where it stands):
  - Rule 3's cut is 0, which reads plainly: neighbours predict a subject's disagreement better than the average does.
  - Gate P for rule 3 also requires false "tied" rates of at most .10 in the U and F worlds.
  - Described, added: R_N with each unit's slope on m removed, for the gain explanation. If rule 3 says "tied" and
    that R_N falls below 0, the tie is a scale difference between the views.
- **Cuts** (recorded 17 Dec 08:26, before any ADNI read; `sim/cuts.json`):
  - S_V: **not even noise** at or below +5.516; **more than even noise** at or above +8.157.
  - S_P: **fewer directions** at or below .870. This is D 5's 5th percentile: the pooled one (.885) gave D 5 a
    false-call rate of .20, so the cut moved as the rules say.
  - S_N: **tied to the person** at or above 0.
  - PR_E, the even-noise participation ratio per width: 24.4 (32 units), 48.6, 88.5, 213.3, 276.7 (1,024).
- **Gate P passes for all three rules.**
- **False calls and power at these cuts** (share of worlds; S_V's median with its 5th and 95th percentiles).

  | world | D | rule 1: not even / as even / more | rule 2: fewer | rule 3: tied | S_V | S_P | S_N |
  |---|---|---|---|---|---|---|---|
  | E even noise | 5 | .05 / .90 / .05 | .05 | 0 | +6.79 [+5.74, +7.90] | .97 | −.102 |
  | E | 7 | .10 / .88 / .03 | 0 | 0 | +6.59 [+5.42, +7.49] | .99 | −.102 |
  | E | 10 | .05 / .93 / .03 | 0 | 0 | +6.60 [+5.61, +7.89] | 1.01 | −.102 |
  | E | 16 | 0 / .90 / .10 | 0 | 0 | +6.61 [+5.76, +8.41] | 1.03 | −.102 |
  | U uneven views | 10 | 0 / 0 / 1 | 0 | 0 | +11.63 [+10.54, +12.99] | 1.02 | −.084 |
  | U | 16 | 0 / 0 / 1 | 0 | 0 | +11.38 [+9.67, +14.49] | 1.03 | −.089 |
  | F few directions | 10 | 1 / 0 / 0 | 1 | 0 | +2.11 [+1.47, +2.83] | .11 | −.100 |
  | F | 16 | 1 / 0 / 0 | 1 | 0 | +1.94 [+0.87, +3.07] | .11 | −.102 |
  | S smooth | 10 | 1 / 0 / 0 | 1 | 1 | +0.11 [+0.06, +0.24] | .33 | +.542 |
  | S | 16 | 1 / 0 / 0 | 1 | 1 | +0.27 [+0.08, +0.56] | .44 | +.381 |
  | H half | 10 | 1 / 0 / 0 | 1 | 1 | +2.98 [+2.45, +3.59] | .64 | +.205 |
  | H | 16 | 1 / 0 / 0 | .50 | 1 | +3.27 [+2.67, +4.09] | .75 | +.122 |

- **How the three rules tell the worlds apart.**
  - Even noise: as even, as spread, not shown. Uneven views: more than even, as spread, not shown.
  - Few directions: not even, fewer, not shown. Smooth: not even, fewer, tied. Half: not even, fewer (half the time
    at D 16), tied.
  - S_V places the disagreement: smooth 0.1–0.3, few directions about 2, half about 3, even about 6.6, uneven about
    11.5.
- **The described statistics' nulls.**
  - The gain share is .0033–.0035 in every world.
  - The cross-seed size correlation is about 0 under E, U and F (5th–95th percentile −.09 to +.11). It is +.63 to
    +.74 under S and +.26 to +.32 under H.
  - At 512 units, e's components for 90% are 220–224 under E and U, 9 under F, 78–110 under S and 192–198 under H.
    TwoNN of e is 104–108 under E and U, 9.3 under F, 10–17 under S and 41–49 under H.
- **Status:** rules, correction 1 and cuts written. The scorer is not built (stage 242's scorer plus the single
  views, PR, R_N and the described statistics, with a reader for W_0). Nothing submitted.

### Build (17 Dec about 08:35; the user: "Build the scorer"; before any submission or ADNI result)

- **Files** (checksums: the first 12 characters of sha256).
  - `score244.py` (c43d44b30473), the cluster scorer.
    - It loads and standardizes with stage 107's `adni_purepy`, unchanged (stage 242's load). The held-out IDs are
      kept in memory, for the cross-seed match only.
    - The statistics use numpy and are copies of noise244's and noise242's.
    - Per width (three seeds): the held-out statistics, five training sets of 396 (seed 244) and the cross-seed size
      correlation. It writes per-code and per-width numbers only.
  - `read244.py` (fb8af2efd31b), the PC reader.
    - Gate G against stage 242's `run/score.json`.
    - Rules 1–3 with correction 1's cuts as constants, checked against `sim/cuts.json` along with PR_E.
    - The described tables, and where S_V falls among the simulated worlds.
    - W_0 and W_pool,0 from noise-free curves: stage 242's held-out RNG keys and stage 150's pooled ones, noise 0,
      10 draws.
  - `job_s244.sh` (31b183a5b041), `submit_s244.sh` (323fcf14c39f) and `wait_s244.sh` (857094afb9fc), as stage
    242's:
    - one CPU job with 8 CPUs and 16–32 GB;
    - the job always exits 0 and ends with DONE or FAILED;
    - every file is checked for a subject ID before it leaves the cluster.
- **Views:** view 1 is T1 and view 2 is FLAIR (`warm.features` stacks them in that order in `warm.py`), so
  x_1 = m + e is the T1 code.
- **Tests** (`test_score244.py`, fdefcb5641c1; `test_score244.log` ends "TEST SCORE244 PASSES").
  - The statistics equal noise244's and noise242's to the last digit.
  - Gate G's route: the held-out TwoNN and noise ratio equal stage 242's pure-Python scorer on the same stand-in.
  - Counts are as documented, one worker gives two workers' numbers, the scorer resumes, and nothing ID-like is
    written.
  - The size correlation matches subjects by ID. Shuffled held-out rows give the same numbers (+.083); unmatched rows
    would give +.108.
  - Direction: views that differ by even noise give dv +3.47 and R_N −.114. Views that differ by a smooth function
    give dv 0.00 and R_N +.292.
  - The reader's cuts equal the simulation's, gate G catches a change of 1e-4, and the rules behave at and beyond
    each cut.
  - End to end on a stand-in.
  - The no-noise calibrations, added 08:41 after the first test run, which injected them. At noise 0 the reader's
    pooled loop gives stage 150's own `calibrate_group` curves exactly (32 units, one draw). Stage 242's held-out
    loop runs at noise 0 with curves that rise with D.
- **Build checks.**
  - The job ran on a stand-in cluster tree: it read 15 stand-in codes and ended DONE, and a rerun refused to
    overwrite. numpy runs in the cluster image (stage 239's job used it).
  - Dry run (`run/dry_run.txt`, 08:34):
    - the cluster's `adni_purepy.py` is the PC's;
    - stage 150's 15 exports, the manifest and the anchor table exist;
    - no `adni/stage244/score.json`, no log and no `stage244/` folder exist yet.
  - **The Run:ai job list failed:** the CLI token on aicheadnode has expired ("Authentication failed. the token has
    expired"). Someone must run `runai login` on aicheadnode before the submission; the submit script checks again
    then.
- **Timing.** The job should take a few minutes (no pure-Python distances). The reader takes about 20–30 minutes
  (ten noise-free calibrations).
- **After the job** (from the repo root):
  `python out/burden_feasibility_20261102/causal/stage244/read244.py out/burden_feasibility_20261102/causal/stage244/run/score.json --out out/burden_feasibility_20261102/causal/stage244/run/read.json --summary out/burden_feasibility_20261102/causal/stage244/run/summary.txt`
- **Status:** built and checked; superseded by the Submission section below.

### Submission (17 Dec 08:59; the user: "Submit after login")

- After the user's `runai login`, `DRY=1 submit_s244.sh` passed every check (08:59). These include the Run:ai job
  list (no `burden-s244` yet), no `adni/stage244/score.json` and no log.
- `submit_s244.sh` (output in `run/submit.txt`) copied `score244.py` (c43d44b30473) and `job_s244.sh`
  (31b183a5b041) into the cluster's `stage244/`, checksums matching. It then submitted `burden-s244` (CPU, 8 cores,
  16–32 GB) and started `wait_s244.sh` (PID in `run/wait.pid`).
- The job ran in under a minute: Run:ai phase Completed, log line `2026-12-17 08:59:43 stage 244 DONE`. Its log's
  last lines are aggregates only: per code the held-out TwoNN of m, T1 and FLAIR, PR(e) and R_N; per width the size
  correlations. `wait_s244.sh` copies back `score.json` and the log at its next poll. The reading follows with
  `read244.py`; gate G first.
- **Status:** superseded by the Reading section below.

### Reading (17 Dec 09:07; `run/summary.txt`, `run/read.json`)

- **Copy-back.** `wait_s244.sh` copied back `score.json` (15 codes, 5 widths) and the job log at 09:04. Neither
  holds a subject ID. Every code read 1,016 training and 396 held-out subjects of the 1,412 kept. The reader ran on
  the PC from 09:04:52 to 09:07:19 (ten workers, one thread each).
- **Gate G passes.** Every code's held-out TwoNN of m and noise ratio equal stage 242's to 1e-6, with its counts.
- **The rules' statistics per width** (held-out subjects; median over the three seeds):

  | width | dv by seed (42 / 1 / 2) | dv | PR(e) / PR_E | R_N (10) |
  |---|---|---|---|---|
  | 32 | +1.42 / +0.78 / +0.50 | +0.78 | .952 | −.016 |
  | 64 | +1.39 / +2.29 / +1.79 | +1.79 | .706 | −.026 |
  | 128 | +2.09 / +2.40 / +1.93 | +2.09 | .515 | −.032 |
  | 512 | +2.67 / +1.44 / +2.96 | +2.67 | .235 | −.045 |
  | 1,024 | +1.80 / +1.44 / +2.34 | +1.80 | .179 | −.038 |

- **VERDICT 1: not even noise.** S_V is +1.797, at or below the cut of +5.516.
  - Even noise gives +6.60 (5th to 95th percentile +5.52 to +8.16).
  - Of the simulated worlds, ADNI's value lies only inside the few-directions world's range (F: +0.91 to +2.92).
- **VERDICT 2: fewer directions.** S_P is .515, at or below the cut of .870.
- **VERDICT 3: not shown.** S_N is −.032, below the cut of 0.
- **Together** they make the pattern correction 1 gave for the few-directions world (F): not even, fewer, not shown.
- **What follows** (rule 1 "not even noise", as written before the results).
  - The calibrations at measured view noise (stages 114, 150 and 242) count disagreement that does not raise TwoNN
    as if it did.
  - W_0 and W_pool,0 are described below.
  - The proposal goes to the user. Finding 9 and A1 are unchanged.
- **W_0 and W_pool,0** (described). Synthetic curves with no view noise, 10 draws: stage 242's held-out RNG keys and
  stage 150's pooled ones. The 32-unit curves are not readable.

  | width | W_0 held-out (42 / 1 / 2) | W_pool,0 pooled (42 / 1 / 2) |
  |---|---|---|
  | 64 | 14.04 / 14.45 / 14.35 | 20.31 / 20.37 / 19.11 |
  | 128 | 15.03 / 15.44 / 15.89 | 19.58 / 20.20 / 20.69 |
  | 512 | 15.60 / 16.81 / 14.00 | 20.02 / 20.84 / 19.10 |
  | 1,024 | 14.80 / 14.40 / 14.35 | 19.59 / 19.72 / 19.49 |

  - Over 128–1,024 units, W_0's median is 15.44 and W_pool,0's is 20.02.
  - For comparison: stage 150's pooled reading at measured noise was 15–16. ADNI's raw held-out TwoNN of m is
    14.8–15.4 at 128–1,024 units.
- **Described.**
  - **Each view apart** (held-out TwoNN, medians; m / T1 / FLAIR):
    - 64 units: 13.64 / 15.42 / 14.35;
    - 128 units: 14.82 / 17.11 / 15.48;
    - 512 units: 15.36 / 17.89 / 15.11;
    - 1,024 units: 14.97 / 17.20 / 15.31.

    T1 reads +1.8 to +2.5 above m at 64–1,024 units; FLAIR reads −0.3 to +0.7 above it. So the single-view excess
    comes from T1.
  - **TwoNN of e** is 16.2, 20.3, 21.9, 22.5 and 21.4 at 32–1,024 units. In the simulation at 512 units it is
    104–108 under E and U, 9.3 under F, 10–17 under S and 41–49 under H.
  - **e's components for 90% of its variance:** 23, 35, 47, 54 and 54. In the simulation at 512 units: 220–224
    under E and U, 9 under F, 78–110 under S and 192–198 under H.
  - **PR(e)** is 45.5–50.2 at 128–1,024 units: the disagreement spreads over about 50 effective directions at every
    width from 128 up.
  - **R_N with 5 / 20 neighbours:** −.096 to −.127 / −.005 to +.010. Pure noise gives about −1/k (−.2 and −.05),
    so ADNI sits about .05–.09 above it at each k. With each unit's slope on m removed, R_N is −.019 to −.046, the
    same as without.
  - **Gain share:** .0032–.0043. The simulation gives .0033–.0035 in every world.
  - **Cross-seed size correlation:** the Spearman correlation of each held-out subject's disagreement length
    between seed pairs is +.365 to +.518, at every width.
    - Under E, U and F it is about 0 (5th to 95th percentile −.09 to +.11); under H +.26 to +.32; under S +.63
      to +.74.
    - So the same people disagree most in every seed.
  - **Training sets of 396** (mean over five sets; median over seeds):
    - noise ratio .019–.042, against .087–.234 held out;
    - TwoNN of m 20.4–32.0, against 11.1–15.4;
    - R_N +.044 to +.069; dv +.04 to +1.07; PR(e) / PR_E .20–.92.
- **The plain explanations named before the results.**
  - **A gain difference:** no. The gain share equals every simulated world's, and removing each unit's slope on m
    leaves R_N unchanged.
  - **Content only one view has:** this predicted a low Δ_V. T1 carries a single-view excess of about +2.3 at
    128–1,024 units that m and FLAIR lack. It is too large for smooth content (S: +0.1 to +0.3) and too small
    for even noise.
  - **Memorisation's leftovers:** predicted rule 2 "fewer directions" and rule 3 "not shown" (world F), which is
    what ADNI shows.
  - **Scan quality per person:** predicted the same people disagreeing most in every seed. The size correlation of
    +.37 to +.52 shows that. It also predicted noise-like rules 1 and 3; rule 1 is not noise-like.
  - **Together:** the disagreement looks like noise in a limited number of directions whose size is a stable
    property of each person's scans. Memorisation's leftovers and scan quality each fit part of this; this stage
    cannot tell them apart.
  - **Set size and standardization:** the same as stage 242's and the simulation's.
- **Against the expectation** (before results; confidence low):
  - rules 1 and 2 came out as expected;
  - rule 3 did not (expected tied, read not shown);
  - S_V (+1.80) sits near the F worlds' (+1.9 to +2.1), not near the S worlds' (+0.1 to +0.3) as expected.
- **Post hoc** (after the reading; synthetic only; `posthoc244_w0_bias.py`, output in `run/posthoc_w0_bias.txt`).
  - Each simulated world's held-out TwoNN of m was read through ADNI's own W_0 inverse and compared with its true D
    (median over worlds of the median over 128–1,024 units).
  - W_0 sits above the truth by:
    - +0.1 / +1.0 in the S worlds (D 10 / 16);
    - +4.9 / +6.2 in F;
    - +4.8 / +5.4 in H;
    - +8.6 / +10.2 in U;
    - +9.3 to +11.9 in E (D 5–16).
  - A few world-widths fall outside the curves: 41 of 80 for E at D 16, 13 for U at D 16, 7 for F at D 16, 3 for
    S at D 10 and 1 for H at D 16. Their medians leave those out.
  - An F world with 10 latents reads W_0 14.94, and an H world with 10 reads 14.75; ADNI reads 15.44.
  - So W_0 is an upper end, and how far it overshoots depends on the disagreement's shape. If ADNI's disagreement
    acts like the F or H worlds, its held-out width is near 10; if it adds nothing, near 15. Post hoc and model-bound:
    not a rule reading.
- **Status** (superseded by the next section): read. Finding 9 and A1 are unchanged. The proposal goes to the user:
  - give ADNI's held-out width as W_0 (at most about 15) beside the raw TwoNN;
  - say that the calibration at measured view noise does not fit ADNI's codes;
  - note, post hoc, that W_0 overshoots few-direction worlds by 5–6.

### Proposal applied (17 Dec 09:17; the user: "Apply the proposal")

- **HANDOFF finding 9** now gives ADNI's held-out width as at most about 15 at 2 mm. The evidence it cites:
  - raw TwoNN 14.8–15.4; W_0 14.0–16.8, median 15.4;
  - the calibration at measured view noise does not fit ADNI's codes (rule 1 not even noise, rule 2 fewer
    directions, rule 3 not shown), and over-corrects (stage 242's out-of-range readings);
  - post hoc, the no-noise reading overshoots few-direction worlds by 5–6, so the width may be nearer 10;
  - pooled readings add memorised training subjects (stage 242), 19–21 on the no-noise curves;
  - stage 150's 15–16 and the 3 mm 14 are kept as pooled readings at measured noise, which rest on both effects;
    3 mm is not read held out.

  It is marked "**Corrected 17 Dec**" with what it said before. The "held-out subjects alone are not read" caveat is
  gone.
- **`paper/CLAIMS.md` A1** has the same claim and evidence. Its status stays DESCRIBED (W_0 is described; the rules
  set before the results give the noise reading). The status column records the 17 Dec correction and the old claim.
- **Status:** read; proposal applied. Nothing committed.
