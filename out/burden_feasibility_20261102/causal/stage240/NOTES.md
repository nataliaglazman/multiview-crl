# Stage 240: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 240: do the 2 mm 20-unit contrastive seeds' seed-specific directions carry anatomy? Stage 187's FreeSurfer readout of each seed's whole code, of the part the other seeds reproduce, and of the three seeds joined, on the 272 held-out subjects (no training; rules written 16 Dec about 16:00, before this stage's code exists or any of its results; after a literature pass on memorisation and seed agreement (`HANDOFF_log.md`, 16 Dec 15:40) the user said "Write the rules" to a no-training check of whether the seed-specific directions carry anatomy; desktop session 9fa814cf)

- **Why.**
  - **The question.** On new subjects, another seed reproduces 77% of what one seed's T1 and FLAIR codes share
    (stage 219: s .566 of w .737). Whether the other 23% matters depends on what it holds.
    - If it holds no anatomy, the seeds' disagreement costs nothing the FreeSurfer anchors can see, and a code built
      from what the seeds reproduce (a consensus code) loses nothing.
    - If each seed holds anatomy the others lack, a consensus code would lose it, and the seeds joined would read
      more than any one of them.
  - **Why it is open.**
    - Agreement has twice come with less anatomy. Temperature .3 (stage 196's T) reproduces more of the shared
      content (stage 236: s +.090) and costs the whole table .030. The 2 mm seeds agree most at step 10,000 (stage
      204: .786 against .721 at 20,000), where anatomy reads about .02 lower. Both fit seed-specific directions that
      carry anatomy.
    - Against that: the part of each seed that the other seeds do not predict is mostly memorised (stage 188: its
      T1–FLAIR agreement is .57–.72 on training subjects and .13–.23 on new ones), and removing memorisation left
      anatomy level (stages 201 and 205).
    - No stage has compared the reproduced part, or the seeds joined, with one seed's code on the FreeSurfer
      readout. Stage 209 used three 2 mm codes together only as the base for its 1 mm question.
  - **What the answer decides** (the literature pass of 16 Dec 15:40):
    - A consensus code if the anatomy sits in the reproduced part. This is how neuroimaging handles ICA's run-to-run
      variation (ICASSO, Himberg et al. 2004; RAICAR, Yang et al. 2008): keep what recurs across runs.
    - An ensemble of seeds if it does not.
    - Whether changes that pin the code down (a fixed similarity prior, a higher temperature) can be expected to cost
      anatomy.
  - **Known before these rules:** every stage read by 16 Dec 15:53. That includes stage 187's and 205's M for C and
    for stage 150's 64-unit codes (values below), stage 188's split, stages 219 and 236's agreement, and stage 204.
    Stage 233 (half the subjects) is training; none of its results exists.
- **Terms.**
  - **C:** stage 131's three 2 mm 20-unit contrastive seeds (42, 1, 2), the exports stages 187, 188 and 205 read.
  - **Training and held-out subjects:** the anatomy readout's 982 subjects with FreeSurfer anchors. 710 are in the
    bank's training split (the contrastive models trained on them); 272 are outside it (new to the models). Stage
    188's split is computed on all 1,552 bank subjects (1,121 training, 431 new).
  - **W, the whole code:** a seed's exported 20-unit code, per view.
  - **S, the reproduced part:** stage 188's shared part. It is what the other two seeds' codes (same view, side by
    side) predict of this seed's code, by RBF kernel ridge with stage 188's 3 × 3 grid of scale and ridge. Each unit
    is standardized on the training subjects. Training subjects are predicted out of fold (5 folds); new subjects
    from a fit on all training subjects. 20 columns.
  - **O, the seed's own part:** W − S.
  - **J, the seeds joined:** the three seeds' codes side by side, per view, 60 columns.
  - **J20:** J's top 20 principal components, fitted on the bank's 1,121 training subjects (stage 181's check S_w).
  - **M:** stage 187's anatomy statistic (`width.per_measure`).
    - The readout is K′ (ridge first, then a kernel per column), cross-fitted over the 982 subjects in five folds
      (`code_to_code.fold_list`, seed 141), with x and y standardized on each fold's fitting rows.
    - Per measure: the R² averaged over the two views; for W, S and O, the median of that over the three seeds; then
      the mean over the readable measures.
    - Two tables, as in stages 187–206: FreeSurfer's whole table (192 readable measures) and the measures' own parts
      at k = 5 (37 readable). A measure is readable when the 2 mm image reads it at .10 or more (unchanged).
  - **Δ_K = M(S) − M(W)** and **Δ_J = M(J) − M(W)**, paired per measure, then the mean over the readable measures.
    Intervals come from 1,000 resamples of the held-out subjects (seed 181), the same for every representation.
- **Subjects read: the 272 held-out subjects.** The predictions are cross-fitted over all 982 subjects as in stage
  187; the rules score them on the held-out subjects only. On the 710 training subjects the own parts are memorised
  (stage 188). There a seed-specific direction can track a subject without carrying anything to new subjects, and
  the question is about new subjects. All-subject and training-subject values are described.
  - On the held-out subjects (stages 187 and 205): C's M is .1862 [.1505, .2127] on the whole table and .0935 [.0621,
    .1126] on own parts. Stage 150's 64-unit codes read .2001 and .1322.
- **Margins from a null simulation, before the scorer is built** (`noise240.py`, on the PC, no ADNI data).
  - **The real design.**
    - Stage 188's split on 1,121 training and 431 new subjects.
    - The readout over 710 training and 272 held-out subjects, scored on the 272.
    - Three seeds, 20 units in each of two views.
    - 253 simulated measures, with the readable share and M levels tuned to C's (whole about .19 and own parts
      about .09 on the held-out subjects). Own parts by `own_parts.own` at k = 5.
    - The real scorer's functions: stage 188's split, K′, M and the resamples.
  - **The codes.**
    - A latent content block wider than 20 (anatomy has no width plateau at these widths, stage 109).
    - Each seed is a different random smooth map of it, plus independent noise in each view.
    - A memorised part: on training subjects, a seed-specific fingerprint shared by the two views; on new subjects,
      fresh noise in each view.
    - Tuned so that C's own-part drops (stage 188: +.45 to +.49) and s / w (stage 219: .77) are matched within .05.
  - **N0, no anatomy in the seed-specific directions.** ~~Every seed's code carries the same content directions; seeds
    differ only in their maps, noise and fingerprints. The measures depend on that content alone.~~ [withdrawn 16 Dec
    17:45: correction 1] As built: seeds also differ in which anatomy-free directions they carry, and the measures also
    depend on content no seed carries; no seed-specific direction carries anatomy.
  - **N1, seed-specific anatomy.** Each seed carries the leading content directions plus a different random subset of
    finer ones, and part of the measures' variance lies in the finer ones. ~~Two strengths, set so that the expected Δ_K
    on the own parts is about −.01 and −.02.~~ [withdrawn 16 Dec 17:45: correction 1] Two strengths, set so that the
    expected Δ_J on the own parts exceeds N0's by about .01 and .02 (q = 1 and q = 6 finer directions per seed).
  - **The margins.** m_K is the 95th percentile of −Δ_K over N0's draws, and m_J the 95th percentile of Δ_J, per
    table. Each is at least .01 (stage 187's level margin). At least 200 draws per scenario.
  - **Checks.**
    - Under N0 the rules read "keeps" and "adds nothing" in at least 90% of draws.
    - Under N1's stronger strength they read "loses" or "adds" in at least 80%.
    - If the held-out design falls short of .80 there, the rules are amended before the scorer is built to read all
      982 subjects, with memorisation named.
    - The margins and the checks' outcomes go in this file before the scorer is built.
- **Gates.** If any fails, nothing is read.
  - **G1 (the readout):** through this stage's scorer, C's M reproduces stage 205's within .002 (whole .185105 over
    all subjects and .186154 held-out; own parts .105498 and .093520). Stage 150's 64-unit codes reproduce stage 187's
    (whole .212581 and .200072; own parts .165860 and .132158).
  - **G2 (the split):** C's own-part drops through this stage's split reproduce stage 188's within .005 (stage 205's
    gate G).
  - **S_J (dilution; stage 181's check S_w):** M(J) ≥ M(J20) − .02 on each table. Where it fails, rule J on that table
    is read with J20 in place of J. Sixty columns dilute the RBF kernel (stage 181); this is the only change.
- **Rule K (does the part the other seeds reproduce keep the anatomy?)** Δ_K on the held-out subjects, per table.
  - **Keeps:** Δ_K > −m_K and the interval's lower end above −.03.
  - **Loses:** Δ_K ≤ −m_K and the interval's upper end below 0.
  - Anything else: unresolved.
- **Rule J (do the other seeds add anatomy?)** Δ_J on the held-out subjects, per table.
  - **Adds:** Δ_J ≥ m_J and the interval's lower end above 0.
  - **Adds nothing:** Δ_J < m_J and the interval's upper end below .03.
  - **Dilutes:** Δ_J ≤ −.03 and the interval's upper end below 0.
  - Anything else: unresolved.
- **Reading together, per table (fixed before results).**
  - **K keeps, J adds nothing: the anatomy sits in what the seeds reproduce.** The seed-specific directions carry
    nothing the anchors see beyond the null. The seeds' disagreement costs no anatomy here, a consensus code loses
    nothing, and pinning the code down need not cost anatomy. For the paper: report the reproduced part, with its
    share.
  - **K loses, J adds: each seed holds anatomy the others lack.** A consensus code would lose it; the seeds joined
    read more. The disagreement costs anatomy, and changes that make seeds agree by making the code coarser trade
    anatomy away, as stages 196 and 204 did. The construction to test next is an ensemble of seeds, against one wider
    code.
  - ~~**K keeps, J adds: the seeds joined read the shared anatomy better than one seed, beyond the null's averaging.**
    Described as it comes; the plain reading is noise that the null underestimates.~~ [withdrawn 16 Dec 17:45:
    correction 1] **K keeps, J adds: each seed holds anatomy the others lack** (N1's pattern in the simulation). Read as
    "K loses, J adds" above.
  - **K loses, J adds nothing: the own part carries anatomy that the other seeds also hold but the split does not
    predict.** A limit of the split, not of the seeds; described.
  - Anything else is described as it comes.
- **Expectation (low confidence, fixed before results).**
  - Whole table: K keeps and J adds nothing. The large global measures ride on the few directions the seeds share
    almost exactly (5 of 20 at R² ≥ .9, stage 184).
  - ~~Own parts: K loses and J adds, at about the margin, because every gain in agreement so far came with an own-part
    loss.~~ [withdrawn 16 Dec 17:45: correction 1] Own parts: K keeps and J adds, at about the margin, because every
    gain in agreement so far came with an own-part loss.
- **Plain explanations, named before the results.**
  - **Shrinkage:** S is a prediction from the other seeds, so it reads less than W even when every seed holds the
    same anatomy. m_K comes from the null.
  - **Averaging:** joining three seeds averages their noise, so J can read more even when every seed holds the same
    anatomy. m_J comes from the null.
  - **Dilution:** 60 columns dilute the RBF kernel (stage 181). Gate S_J.
  - **Width:** wider codes read more (64 units against 20: own parts .132 against .094 on the held-out subjects,
    stage 187). Rule J asks whether the other seeds add anatomy, not whether joining seeds beats training wider. J
    against one 64-unit code is described.
  - **The readout's fitting rows:** the readout is fitted across all 982 subjects, 710 of them with memorised own
    parts, and what it learns there may not carry to new subjects. If anything this lowers W and J on the held-out
    subjects, which favours "keeps" and "adds nothing". Named; a readout fitted on the held-out subjects alone is
    described.
  - **Seed noise:** three seeds; M takes the seeds' median per measure, as in stages 187–206.
  - **The split's predictor:** another predictor would move content between S and O. The null uses the same one.
- **Described.**
  - M(W), M(S), M(O), M(J) and M(J20) per table, each with its interval, on the held-out, all and training subjects;
    Δ_K and Δ_J on all subjects and on the training subjects.
  - M(O) against a 20-column noise representation through the same scorer: does a seed's own part read any anatomy
    on new subjects?
  - J20 against W (a pooled 20-unit code at matched width), and J against stage 150's 64-unit codes (joining seeds or
    training wider).
  - The readout fitted on the held-out subjects alone (five folds within the 272), for W, S and J.
  - CV (stage 220's three V100 seeds of the same recipe): the same contrasts, as a replica.
  - The ten measures that move most in Δ_K and in Δ_J (names and values; aggregates only).
- **Where it runs.** One CPU Run:ai job on the cluster checkout, as in stages 205 and 236. Codes, exports and
  FreeSurfer tables stay there; only aggregates come back. Inputs: stage 131's C exports, stage 220's CV exports,
  stage 150's 64-unit exports, stage 187's anchors and readout modules (`adni_anchors`, `own_parts`, `retrain`,
  `code_to_code`, `width`), and stage 205's copies of `memorisation.py` and `batches.py`.
- **Files:** `core240.py` (the statistic, shared by the simulation and the scorer), `memorisation.py` (stage 188's,
  unchanged copy), `noise240.py` and `run_noise240.sh` (the simulation and the margins, outputs in `sim/`); built after
  the margins: `score240.py` and `test_score240.py`, `job_s240.sh`, `submit_s240.sh`, `wait_s240.sh`, and
  `batches.py` and `seed_stability.py` (stage 205's and stage 219's, unchanged copies; `batches.py` imports
  `seed_stability`). Section "The scorer as built" below.
- **Status:** rules written; correction 1 written; margins and both checks recorded (16 Dec 21:30); scorer, tests
  and job scripts built (22:10); simulation done (22:24); `DRY=1` dry run passed (22:28); submitted
  `burden-s240` 17 Dec 08:04 on the user's OK (all submit checks passed again; ran on dgx1-a); done 08:08; read
  17 Dec (section "Result" at the end).

### Correction 1 (16 Dec about 17:45; after the simulation's pilot, before the scorer exists or any result)

- **What the pilot showed** (12 draws per scenario, the design below, held-out subjects; mean ± SD over draws, then
  the mean interval half-width).

  | scenario | Δ_K whole | Δ_J whole | Δ_K own | Δ_J own | M(W) own |
  |---|---|---|---|---|---|
  | N0 | +.0053 ± .0013 (.0018) | +.0039 ± .0010 (.0017) | +.0065 ± .0017 (.0036) | +.0040 ± .0018 (.0035) | .090 |
  | N1, q = 1 (8 draws) | +.0050 | +.0077 | +.0060 | +.0120 ± .0049 (.0051) | .091 |
  | N1, q = 2 | +.0047 | +.0102 | +.0052 | +.0182 ± .0059 (.0056) | .095 |
  | N1, q = 4 | +.0058 | +.0120 | +.0067 | +.0220 ± .0074 (.0054) | .106 |
  | N1, q = 6 | +.0049 | +.0146 ± .0025 (.0023) | +.0053 | +.0240 ± .0077 (.0056) | .120 |

- **Rule K cannot see anatomy that one seed holds alone.** M takes the seeds' median per measure. A direction only one
  seed carries raises that seed's R², not the median's; a direction two seeds carry reaches the median, and then the
  other seeds predict it and S keeps it. So Δ_K stays at N0's level under N1 (+.005 to +.007 at every q). It is
  positive because S, predicted from the other seeds, is cleaned of this seed's fingerprint and noise (a plain
  explanation added below). Rule J sees it: J holds every seed's directions, the median seed only the shared ones.
- **Changes** (each marked where it stands):
  - N1's strengths are set on Δ_J: q = 1 and q = 6 of the 12 finer directions per seed (pilot: Δ_J on own parts
    +.008 and +.020 above N0). q = 6 is the stronger, for the check.
  - N0, as built: seeds also differ in which 6 of 12 anatomy-free directions they carry. They are what lets s / w
    reach C's .77: w counts every direction the two views share, s only those another seed also holds (checked
    17:56, two draws each: s / w .96 without them, .79 with them). The measures also depend on content no seed
    carries: the 12 finer directions in N0, and 4 dense directions in both scenarios (the content is wider than 20
    units). With no dense content the image and the code read the same directions and the readable count could not
    reach C's without M rising past it.
  - "K keeps, J adds" reads as each seed holding anatomy the others lack (N1's pattern). "K loses, J adds" keeps that
    reading, with the split also losing part of what the median seed reads.
  - Rule K stays, with a narrower meaning: does the reproduced part read what one seed (the seeds' median) reads, so
    that a consensus code costs nothing against a single seed? Whether the seeds hold anatomy the others lack rests on
    rule J.
  - The expectation for own parts becomes K keeps and J adds, at about the margin.
  - **Plain explanation added — denoising:** S drops this seed's fingerprint and unit noise, so in the null it reads
    slightly more than W. m_K comes from the null.
- **Unchanged:** M, Δ_K, Δ_J, the margins' definition (95th percentile over N0, floor .01), the gates, rules K and J,
  the checks (N0: keeps and adds nothing in at least 90%; N1 at q = 6: loses or adds in at least 80%) and the
  amendment to all 982 subjects if the held-out design falls short.

### The simulation as built (`noise240.py`; calibrated 16 Dec 16:20–17:10 on simulated data only)

- **Latent content:** 8 leading directions (scale .85^j), 12 finer and 12 anatomy-free directions (scale .25), and 4
  dense directions (scale .5) no seed carries; each view reads every direction with noise .05.
- **Seeds:** each carries the 8 leading directions and 6 more (N0: 6 of the 12 anatomy-free ones, drawn per seed; N1:
  q of the 12 finer ones and 6 − q anatomy-free ones), through stage 188's `mixing` (scales .6–1.4), plus curves (.3 ×
  stage 188's `harmonics` of the leading directions), a fingerprint (6 directions, scale .18; shared by the views on
  training subjects, fresh in each view on new subjects) and unit noise .05.
- **Measures (253):** the leading directions (loadings .85), 1–2 finer directions each (loadings 2.0), curves (.2),
  the dense directions (1.0) and noise (SD log-uniform on 2–5.5). The image: every latent direction on 64 columns,
  noise .3 per column. Own parts by `own_parts.own` at k = 5 on the training rows; readable as the scorer's.
- **Calibration against C (N0).**
  - The codes (2 draws per setting, three sweeps): cross-seed share .878 (C .86–.88); own part .651 → .189 (C .57–.72
    → .13–.23), drop .462 (C +.445 to +.489, target met); whole code .953 → .885 (C .96 → .81; new subjects agree more
    than C's, described); s .511, w .675, s / w .758 (C .566, .737, .768, target met).
  - The measures (3 draws per setting, ten sweeps): whole table 172 readable at M(W) .182 (C 192 at .186); own parts
    44 readable at M(W) .090 (C 37 at .094).
- **Draws:** 200 for N0 and 200 for N1 at q = 6 (the check); 100 for N1 at q = 1 (described). Seeds `[240, draw,
  q]`; the pilot's draws (from 500) are not reused. Each draw: stage 188's split, stage 219's s and w, both tables through `core240.anatomy` on the
  held-out and all subjects, and the realism numbers.

### Margins and checks (200 draws per scenario)

- The simulation started 16 Dec 17:51 (`sim/run.log`). Two earlier starts were stopped: 17:36, to share one
  cross-fit between the two tables (the same predictions, a test checks it), and 17:45, which ran at low priority
  beside another session's job.
- **N0, 200 draws (done 19:34; `sim/n0.json`).**
  - **The margins: m_K = m_J = .01 on both tables** (and m_J20 = .01), on the held-out and on all subjects. Every
    95th percentile is below the floor: −Δ_K −.003 on both tables; Δ_J .0064 (whole) and .0080 (own); Δ_J20 .0073
    and .0090.
  - Means on the held-out subjects: Δ_K +.0051 (whole) and +.0060 (own); Δ_J +.0043 and +.0049. Mean interval
    half-widths .0019 and .0018 (whole), .0038 and .0037 (own).
  - **Check under N0: passes.** "Keeps" and "adds nothing" in 100% (whole) and 99.5% (own) of draws on the held-out
    subjects (needed: 90%). Gate S_J passed in every draw.
  - Realism over the 200 draws: cross-seed share .873; own part .673 → .197, drop .477; whole code .953 → .877; s
    .530, w .684, s / w .774; readable 162 (whole) and 40 (own); M(W) on the held-out subjects .185 and .0935 (C .186
    and .0935).
  - Caveat: the simulated intervals of Δ are narrow because S and J come from the same seeds. Between separately
    trained arms the real paired intervals were wider (half-widths .010–.017, stage 205). If the real Δ intervals are
    wider, the interval conditions in rules K and J bind more; the margins do not change.
- **N1 at q = 6, 200 draws (done 21:24; `sim/n1_q6.json`).**
  - **Check under N1: passes on the held-out subjects**, so the rules stay on the 272 and the amendment to all 982
    subjects is not needed. "Adds" in 94.5% (whole) and 100% (own) of draws (needed: 80%); "keeps" and "adds nothing"
    in 5.5% and 0%. On all 982 subjects: 97% and 100%. Gate S_J passed in every draw.
  - Means on the held-out subjects: Δ_J +.0146 (whole) and +.0255 (own), half-widths .0023 and .0057; Δ_K +.0043 and
    +.0055, so rule K reads "keeps" here as it does under N0 (correction 1). M(W) .196 and .117; M(J) .211 and .143.
  - Realism (q = 6): cross-seed share .876, own drop .478, s / w .779.
  - **Caveat, the J20 fallback is weak.** Where gate S_J fails, rule J is read with J20. Read that way, rule J says
    "adds" under N1 at q = 6 in 12.5% (whole) and 63% (own) of draws, below the 80% check, because J20 keeps only 20 of
    the joined code's 60 columns (Δ_J20 +.0078 and +.0116 on average). Under N0 it says "adds nothing" in 100% and
    98.5%. So on a table where S_J fails, "adds nothing" read with J20 is weak evidence and is reported with these
    rates; "adds" read with J20 stands. The rules are unchanged.
- **N1 at q = 1, 100 draws (described; done 22:24; `sim/n1_q1.json`).** "Adds" in 14% (whole) and 68% (own) of draws
  on the held-out subjects; Δ_J +.0080 and +.0126 on average. One finer direction per seed is at the edge of what the
  rules can see on own parts, and below it on the whole table. `sim/margins.json` (all three scenarios) gives the
  same margins and rates as above.

### The scorer as built (16 Dec 21:30–22:10, after the margins and checks above; no result exists)

- **`score240.py score`** (the cluster):
  - Loads C, CV and the 64-unit exports twice, by `batches.load` (the split's arrays) and by
    `adni_anchors.representations` (the readout's, with the image), and refuses if the arrays differ.
  - Splits C and CV with `core240.split` (stage 188's `memorisation.decompose`). Gate G2 is read from
    `split_stats`, `memorisation.measure`'s numbers on the same parts (a test checks them equal to 1e-12).
  - Adds S, O, J and J20 per group (`core240.derived`) and a 20-column noise representation, then reads both tables
    through `core240.anatomy` on the held-out, all and training subjects, with the ten movers per contrast.
  - Groups: C, C_S, C_O, C_J, C_J20, the same for CV, c64, noise, image. Contrasts: K (C_S − C), J (C_J − C), J20
    (C_J20 − C), J_vs_J20, O_vs_noise, J_vs_c64, and CV's with a CV_ prefix.
  - Gate G1 against stage 205's and 187's values.
  - The held-out-only readout (five folds within the 272) for W, S and J on the main analysis's readable measures
    (recomputed from the image; the counts must match).
  - Records the hash of every study module it loaded. Writes only aggregates.
- **`score240.py rules`** (the cluster, then again on the PC by `wait_s240.sh`, which compares the two):
  - If gate G1 or G2 fails, nothing is read.
  - Otherwise per table: gate S_J, rule K with m_K, rule J with m_J (or J20 with m_J20 where S_J fails, carrying the
    caveat above), and the reading from `core240.READINGS`.
  - CV gets the same rules as a described replica.
  - The margins in the file are the simulation's, and the J20 rates are recomputed from `sim/` by the tests.
- **Where it runs:** one CPU Run:ai job (`burden-s240`: 16 CPUs requested, 32 limit, 64 GB). The job's path is
  `stage240`, `stage187`, `stage90`, the study root, the shim. The cluster keeps `panel_check.py` (K′'s `LooKernel`),
  `chart_check.py` and `pool_check.py` in `stage90/`; the PC keeps them at the study root.
- **`submit_s240.sh`'s checks** (read-only, before any copy):
  - The tests pass on the PC.
  - The three copied modules are unchanged.
  - The margins equal `sim/margins.json`.
  - Every study module the scorer loads resolves on the cluster, by the job's path, to a byte-identical copy of the
    PC's: 27 of 29 do (checked 16 Dec 21:40). `bank.py` and `warm.py` differ and are exempt: they are imported but
    never run on the scorer's path (`chart_check`'s simulated bank; `adni_anchors.floor`'s encoder for untrained
    floors).
  - The repository's packages are not shadowed. The 15 inputs exist. No job or result for stage 240 exists. Run:ai is
    logged in.
- **Tests:** `test_core240.py` (12) and `test_score240.py` (11). The latter covers the margins and J20 rates against
  `sim/`, the paths, the plan, the split's numbers, gates G1 and G2, the rules' readings (including the J20 fallback
  and a failed gate), and the whole path after loading on small stand-ins (it runs, writes only aggregates, and the
  rules read its output).

### Result (`burden-s240` ran 17 Dec 08:04–08:08; aggregates in `run/`, checked for subject IDs; the PC's reading of
`score.json` equals the job's; read 09:00)

- **Gates:** G1 passes (largest gap .000000: C's and the 64-unit codes' M equal stages 205 and 187's); G2 passes
  (C's own-part drops equal stage 188's: .489, .445, .460). S_J passes on both tables, so rule J is read with J.
- **Whole table (192 readable measures, 272 held-out subjects):** M(W) .186, M(S) .188, M(J) .216, M(J20) .195.
  Rule K: Δ_K +.002 [−.003, +.009] → keeps. Rule J: Δ_J +.030 [+.017, +.042] → adds.
- **Own parts (37 readable measures):** M(W) .094, M(S) .092, M(J) .123, M(J20) .098. Rule K: Δ_K −.002
  [−.008, +.004] → keeps. Rule J: Δ_J +.030 [+.019, +.041] → adds.
- **Reading, both tables (with correction 1): each seed holds anatomy the others lack.** The part each seed shares
  with the others reads what one seed reads, so a consensus costs nothing; the three seeds together read about .03
  more R² than one (16% more on the whole table, 32% on own parts), three times the margin.
- **Expectation:** whole, "K keeps, J adds nothing": wrong. Own parts, "K keeps, J adds at about the margin": right
  in direction, but at three times the margin.
- **Described (no rule):**
  - The CV replica (stage 220's V100 seeds) reads the same: keeps and adds on both tables (Δ_J +.033, +.031).
  - All 982 subjects and the 710 training subjects give the same Δ_J (+.030 whole; +.044 and +.049 own). On own parts
    over all 982, Δ_K is slightly negative (−.005 [−.008, −.001]): there the shared part loses a little.
  - Width alone does not explain J: J reads more than J20 (+.021 whole, +.026 own) and more than the 64-unit codes on
    the whole table (+.016 [+.003, +.029]); on own parts J and the 64-unit codes are level (−.009 [−.025, +.008]).
  - J reaches the image's kernel readout on the whole table (M .216 against .197); on own parts it stays below
    (.123 against .152).
  - The seed-specific part O alone reads below zero (−.009 whole, −.020 own) but above matched noise (+.033, +.023):
    its anatomy shows only alongside the rest of the code.
  - With the readout fitted on the 272 held-out subjects alone, Δ_J shrinks to +.011 (whole) and +.013 (own), both
    above zero: the kernel needs more subjects to use the extra columns.
  - The measures that gain most from J are volumes: fourth ventricle (+.16 whole, +.18 own), WM hypointensities,
    third and right lateral ventricle, cerebellar cortex and WM, total and cortical GM and WM.
- **Plain explanations against this reading:** averaging (three noisy copies of one code) is the null's N0, whose
  Δ_J stays below .008 in 95% of draws; the real +.030 sits far above it, so averaging alone does not explain it,
  provided N0's realism holds (its seeds' agreement and own drop match C's; its whole_new and a_new do not, as noted
  under "Margins and checks").

