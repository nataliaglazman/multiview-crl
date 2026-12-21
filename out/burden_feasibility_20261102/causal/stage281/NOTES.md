### Stage 281: does the best recent contrastive code read features the autoencoder fails to read? (no training; claimed 20 Dec 18:32, rules written 20 Dec about 18:37, before this stage's code or any of its results; desktop session 7cb2b6d1; the user's words: "can we find the best model over the last 2-3 days (e512 with early stoppping and scan only etc) and run a thorough readout comparison on it to an autoencoder? i want to see if any of the features that failed ont he autoencoder were in the contrastive model")

- **Why.**
  - Since 18 Dec, E512 (stage 251: the InfoNCE on the autoencoder's encoder, 512 units) has been changed one lever at
    a time to stop it memorising. Each arm was read by three measures: memorisation (stage 188's own-part drop; lower
    is better), held-out FreeSurfer anatomy (stage 187's M on the 272 held-out people, whole table / own parts) and
    seed agreement (stage 260 S's top-20 a).

    | arm (stage) | median drop | held-out M, whole / own | a |
    |---|---|---|---|
    | E512 (251) | .467 | .228 / .187 | .917 |
    | K_stop: E512 stopped early (267) | .206 | .241 / .190 | .951 |
    | R: E512 on the scan alone (267) | .305 | .276 / .231 | .966 |
    | **R_stop: R stopped early (272)** | **.180** | **.281 / .232** | **.969** |
    | H: C's extractor on the scan alone (273) | .278 | .288 / .251 | .962 |
    | G: R with a 3³ grid before the linear map (274) | .223 | .277 / .233 | .967 |
    | augmentation, moderate / strong (266) | .277 / .129 | level / unresolved against E512 | .938 / .934 |

  - **The best code read so far is R_stop:** stage 267's R runs (E512's job on the scan alone, no residual channel)
    at the step stage 267's early-stopping rule picks: 8,000 / 16,000 / 8,000 steps for seeds 42 / 1 / 2. It memorises
    least and agrees most, and its anatomy is level with H's, which memorises more. Stage 280 (G stopped early) has
    rules but no run yet; its expectation is no better than R_stop.
  - **The autoencoder is ae512** (stage 175). Each view's encoder is R_stop's network (four stride-2 convolutions with
    16, 32, 64 and 64 channels, flatten, one linear map 13,824 → 512), on the scan alone, trained to rebuild its own
    scan (uniform batches, no moves, AdamW at 1e-3, stopped at its best validation epoch). Held-out M .240 / .185.
  - So on average R_stop reads more of FreeSurfer's table than ae512 (+.041 / +.047, not paired). An average can
    hide single features. The question here is per feature: **which features does ae512 fail to read, and does
    R_stop read them?** And the reverse.
  - **Known before these rules:** every result in HANDOFF and the stage notes by 20 Dec 18:30. No per-feature value of
    R_stop has been computed (stages 267 and 272 saved only averages). ae512's per-measure values are known only
    through stage 185's ten largest leads over c512 (posterior fossa: cerebellar cortex, brainstem, fourth ventricle)
    and stage 181's lesion own part (ST128SV: the contrastive lead at 20 units fades with width, gone in FLAIR at 512
    units). The label counts of stages 142, 146, 173 and 208 are known (gate L).

#### Codes (exports on the cluster; nothing is trained)

- **R_stop:** stage 272's exports, `adni/stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s{seed}_step{k}k.npz`
  with k = 8, 16, 8 for seeds 42, 1, 2 (stage 272's `stops`; gate T checks them).
- **ae512:** stage 175's `adni/stage175/ae96_u512_s{seed}/trained.npz`, seeds 42, 1, 2.
- **Described only:**
  - **The untrained network:** ae512's untrained twins (`untrained.npz` beside each: the same network with random
    weights, on the scan alone). R_stop's start was E512's untrained draw with its residual channel cut: the same
    network, another draw. So the twin stands for "the network before training" for both codes.
  - **The image:** each scan's 64 principal components (stage 187's `image`, the reference M's readability uses).
- Every code holds the same 1,552 people in the same order: 1,121 the encoders trained on, 431 new (275 validation,
  156 test). `adni_anchors.representations` refuses otherwise.

#### Features (every one read from every code)

1. **FreeSurfer, whole:** stage 187's table (stage 138's measures, transformed and residualized on log ICV), all 254
   measures (not only the 192 the image reads), on the 982 people with anchors (710 trained on, 272 held out).
2. **FreeSurfer, own parts:** each measure minus the table's top 5 principal components fitted on the training people
   (stage 187's k = 5), 254.
3. **Clinical labels,** each matched to the person's T1 by its own stage's code, unchanged:
   - stage 142's (`added_value.clinical`): age, male, years of education, APOE4 alleles; plasma p-tau217, Aβ42/40,
     NfL and GFAP (log; the UPenn draw nearest the T1 within 180 days); MMSE; diagnosis (CN 0, MCI 1, AD 2);
   - stage 146's (`more_labels.targets`): CDR-SB and ADAS-13 slopes and conversion; tau PET (meta-temporal,
     entorhinal); CSF Aβ42, p-tau, tau, p-tau/Aβ42 and Aβ42/40; ADAS-13, CDR-SB, FAQ, MoCA, RAVLT immediate and
     delayed, logical memory delayed, animal fluency, Trails B, GDS; left-handed, Hispanic, not white;
   - stage 173's (`new_labels.labels`): WMH (UC Davis; log, adjusted for ICV), DTI full white matter FA, MD, AD and
     RD and FA and MD per tract (110), amyloid Centiloid and positivity, systolic and diastolic pressure, pulse, BMI,
     Hachinski score, four medical-history items;
   - stage 208's ASHS subfields (`subfields208.match_ashs`: 14 log volumes, QC at least 2 on both sides, within 30
     days), each residualized on log ASHS ICV by a line fitted on the training people (as FreeSurfer's measures are on
     log ICV).
   - A label is read if at least 100 people have it. It enters the rules if at least 50 of them are held out;
     otherwise it is described.
- Families for reporting: FreeSurfer whole; FreeSurfer own parts; cognition and diagnosis; prognosis; fluids and PET
  (plasma, CSF, tau and amyloid PET); white matter (WMH, DTI); vascular and person (vital signs, Hachinski, medical
  history, demographics, APOE4, traits); hippocampal subfields.

#### The readout

- **Stage 187's reader with stage 260 W's wide grids (the wide reader).** K′: ridge with a penalty per label by
  leave-one-out, then RBF kernel ridge on its residual with a setting per label by leave-one-out. Gamma × width 1/16 …
  4 (seven values), alpha 10⁻³ … 10² (six), ridge penalties 10⁻³ … 10⁵ (17). Stage 260's `make_predict_k`, unchanged;
  every fit's chosen settings counted.
  - Why not stage 187's own grid: it stops early (stage 260: 98% of fits at the top gamma, 56–90% at the top ridge
    penalty). That pulls weak features down for every code, so it could make features "fail". The wide grid's ridge
    stage is off its ends.
- Cross-fitted over five folds of the people with the label (stage 141's `fold_list` over their rows, training people
  first). Each view's code is read separately.
- **Clinical labels** are residualized on acquisition inside each fold, by least squares fitted on the fitting folds
  (stage 173's adjustment). Acquisition is stage 143's one-hot (site, T1 protocol, FLAIR protocol, ADNI4 protocol,
  phase, field strength), plus the amyloid tracer for Centiloid and positivity. So a code cannot read a label through
  the scanner. FreeSurfer is read as stage 187 read it, unadjusted.
- **Held out:** R² on the held-out people with the label (neither encoder trained on them), from their out-of-fold
  predictions. The rules read held-out R². All people are described.
- **Per feature f and code c:** r_c(f), the seeds' median of the view-averaged held-out kernel R² (stage 187's
  per-measure statistic, `width.per_measure`). Per seed, r_c,s(f): seed s's view-averaged held-out R².
- **Δ(f) = r_R(f) − r_A(f)** (R_stop minus ae512), with a 95% interval from 1,000 paired resamples of the held-out
  people, shared by every code: stage 181's (seed 181) for FreeSurfer, as stage 187; seed 281 for each clinical group.

#### Rule F (per feature; features with at least 50 held-out people)

- **ae512 fails f:** r_A(f) < .10, stage 187's readability bar.
- **Contrastive only (R_stop reads what ae512 fails to read):** ae512 fails f, r_R(f) ≥ .10, Δ(f) ≥ .05 with its
  interval above 0, and every R_stop seed above every ae512 seed (r_R,s > r_A,s′ for all nine pairs; probability 1/20
  when the six seeds are exchangeable).
- **Autoencoder only:** the same with the two codes swapped.
- Every other feature is **both read** (both ≥ .10), **neither** (both < .10), or **unresolved** (one ≥ .10 and the
  other < .10, without the margin, the interval or the seed condition).

#### Reading (fixed before results)

- N_C = the number of contrastive-only features; N_A = the number of autoencoder-only features.
- n95 = noise check N's false count (below): what rule F lets through when both codes read every feature equally well,
  at this stage's numbers of people and features.
- **"Yes: R_stop reads features that ae512 fails to read"** if N_C > n95. Each is listed with its values, by family.
- **"None beyond noise"** if N_C ≤ n95. Listed features are then described as possibly noise.
- The same for N_A: "ae512 reads features that R_stop fails to read" or "none beyond noise".
- **With each listed feature, described:** both codes' reads per view and per seed; the ridge reads; all people; the
  image's read; and the untrained twin's read (seeds' median), which says what training did:
  - twin ≥ .10 and ae512 < .10: **the autoencoder's training dropped it**;
  - twin < .10: **the untrained network does not read it; contrastive training put it in**.

#### Noise check N (on the PC, before the job; a simulation at this stage's numbers)

- Three made-up worlds, each with 1,552 people (the first 1,121 "trained", the rest held out) and 25 latent factors
  (about ADNI's held-out shared width, finding 9).
- **Two codes that read every feature equally well:** each code, seed and view is a 512-unit draw of random tanh
  features of the factors plus its own noise, all from one generator. The noise is sized so the mean held-out read of
  readable whole-like features is about .25 (stage 187's M).
- **Features at this stage's numbers:** 254 whole-like (signal share up to .6) and 254 own-like (up to .3) on 982
  people with 272 held out; clinical-like groups of 25, 25, 10 and 10 labels on 1,412, 1,237, 607 and 290 people
  (the real groups' sizes), held out in the bank's share.
- Each feature is read by this stage's reader on its folds and resamples, and rule F is applied in both directions.
  Six false counts (three worlds × two directions).
- **n95 = the largest of the six.** If their mean is above 3, the margin rises from .05 to .08 before any real read,
  recorded here as an amendment, and the check is run again with it.

#### Gates (if one fails, nothing is read)

- **R (replica):** under stage 187's own grid, R_stop's held-out M is stage 272's (.280704 whole, .232381 own) and
  ae512's is stage 251's (.240432, .184586), each within .002, over the measures the image reads. This checks the
  codes, the people and the reader.
- **T:** three seeds per code; R_stop's steps are stage 272's stops (8,000 / 16,000 / 8,000); every code holds the
  1,552 people in one order.
- **L (labels):** each builder's counts equal its stage's: stage 142's (main 1,412; MMSE 1,400; plasma 607; diagnosis
  1,412; age, male, education, APOE4 1,129), stage 146's and stage 173's `counts`, stage 208's 1,203 ASHS people. This
  checks the builders and tables are the ones read before.
- **N:** noise check N ran, and n95 is written here before the job is submitted.
- **S:** no subject ID in anything copied back.

#### Plain explanations, named before the results

1. **Noise across many features.** About 680 features. Per feature, held-out R² has a standard error of about .03–.05
   at 272 people, more on smaller labels. The margin, the interval and the seed condition limit this; noise check N
   counts what still passes.
2. **Picking by ae512's low read.** Features are picked because ae512 reads them below .10, then compared. Regression
   to the mean then favours R_stop on the picked features. Noise check N picks the same way.
3. **R_stop reads more anatomy on average (+.04).** A feature near .10 for both codes falls on R_stop's side more
   often. N_C counts features, not a mechanism. Described: per family, the median Δ over features both codes read.
4. **The reader's grid** (stage 260). The wide grid is used. The share of fits at each end is described, and a listed
   feature whose fits sit at an end is marked.
5. **Curvature** (stage 261). At ADNI's numbers a curved code reads lower. "Fails" means this reader does not read it
   at this number of people, not that the code lacks it.
6. **The autoencoder's pipeline** (stage 251). On one network and one pipeline, the InfoNCE and reconstruction read
   anatomy alike. R_stop and ae512 differ in the loss, the moves, the batches, the optimizer and the stopping. A
   contrastive-only feature may come from any of these. This stage cannot say which.
7. **Memorisation.** R_stop memorises (drop .180). Held-out reads avoid its training people; all-people reads are
   described.
8. **Acquisition.** Clinical labels are adjusted for the scanner; FreeSurfer is not (stage 187).
9. **The views.** Reads are view-averaged. Per view is described (WMH, for example, is a FLAIR feature).
10. **Seeds stop at different steps** (8,000 / 16,000 / 8,000).

#### Described (no rule)

- Per feature: both codes' reads per view and per seed, held out and all people; the ridge reads; the image; the
  untrained twin; Δ with its interval.
- Per family: the count in each cell, the median Δ over features both codes read, the family's mean read per code.
- A figure: per feature, ae512's held-out read against R_stop's, by family, with the .10 lines and the listed features
  named (`features.png` with a CSV twin).
- The share of fits at each end of each grid, per code.

#### Expectation (before results, low confidence)

- ae512 fails (below .10) on most own parts and most clinical labels. It reads age, sex, most whole measures, WMH and
  DTI above .10.
- N_C about 10–30, above noise ("yes"): mostly FreeSurfer own parts and small whole measures (deep grey, medial
  temporal, hypointensities), from R_stop's higher anatomy on average. N_A about 0–5, perhaps posterior fossa
  measures (stage 185).
- Clinical labels: the two codes within .05 on most, with at most one or two contrastive-only (diagnosis, MMSE, tau
  or CSF are the candidates).

#### Amendment A1 (20 Dec, about 18:45, before any real read; from noise check N's pilot)

- The pilot (`sim_pilot.json`: one world, 40 whole-like features, 153 s) read .19 on average for the readable
  whole-like features, not the .25 the check asks for: the made-up codes recover about .48 of each feature's signal
  share. So the largest signal shares rise from .6 / .3 to **.8 / .4** (whole-like / own-like), and the clinical-like
  ones to .6.
- The clinical-like groups take the real label counts, **30, 114, 15 and 14 labels** on 1,412, 1,237, 607 and 290
  people (173, as many as the real clinical labels; was 25, 25, 10 and 10), so the check sees as many candidates as
  the real read. Their acquisition block is a made-up 50-site one-hot, removed inside each fold as the real one is.
- Nothing else changes. The pilot's false counts (0 and 0 on 40 features) are not part of n95.

#### Built (20 Dec about 19:05, before any real read)

- **Files:** `core281.py` (the reader and rule F, shared by the check and the scorer; f670bf5e227f), `score281.py`
  (the cluster's score and the PC's rules; 89e58ef37959), `sim281.py` (noise check N; bd458dc94bec),
  `test_score281.py`, `job_s281.sh`, `submit_s281.sh`, `wait_s281.sh`.
- **22 tests pass** on stand-in data (no ADNI file): rule F's cells at their edges; the per-feature statistics;
  the reader with stage 187's grid predicts as `recross.cross_predict` (within 1e-10), with this stage's per-label
  counting installed; the acquisition adjustment gives stage 173's `new_labels.cross_read` targets; a positive control
  both ways (a feature only one code reads lands in that code's cell, a noise label in neither); the amyloid labels
  grouped apart (they take the tracer); the four builders joined (families, non-finite values dropped, ASHS volumes
  residualized on the training people's line, a label from two builders refused); `score()` end to end on stand-in
  exports, then `rules()` with the figure; each gate failing.
- **Added in the build, described only (no rule changes):**
  - A read that is not a number (a label constant on its held-out people) gets no cell; it is listed apart.
  - Plain explanation 4's mark: a listed feature is marked when more than half of one code's fits for it (seeds ×
    views × folds) sit at one end of the kernel's gamma grid, its alpha grid or the ridge stage's penalties.
  - Gate T also checks every code's people (1,121 / 431). Gate S is checked again on the PC (no subject ID in
    `score.json`). A label from two builders stops the job (none is expected).
  - Gate N passes only with six false counts at this stage's bar and margin, their mean at most 3.
  - For the user's question, counted: the features ae512 fails (below .10) and how many of them R_stop reads at .10
    or more, with or without rule F's margin, interval and seeds; and the reverse.
- **The cluster's modules** have the PC's checksums (stage 187's seventeen imported modules and `measure_names.json`,
  `score260.py` 1b4d75bfdf3e, `score251.py` ed7f0c2d2c2e, `subfields208.py` 107333f0ee06, `residual.py`
  a77c6515dc4f). The reader's `panel_check.py` (92e7c6423f08) and `pool_check.py` sit in the cluster's `stage90/`, as
  for stage 260, so the job's path holds it. The job checks every checksum and where each module is imported from.
- Noise check N ran on `core281.py` before the build's two described additions (the per-label grid counting and the
  not-finite cell). Neither changes a finite read or its cell.
- **Expected run time:** FreeSurfer about 20 minutes; the clinical labels about 35 groups of people, about 24 of them
  over 1,000 people, 20 reads each: 1.5–4 hours on 16 cores.

- **Noise check N result: n95 = 0** (20 Dec, 18:45–19:13; `sim.json`, `sim.log`). Three made-up worlds, both
  directions: false counts 0, 0, 0, 0, 0, 0 (mean 0), so the margin stays .05 (gate N passes). Readable whole-like
  features read .231–.232 on average (the rules ask about .25); the clinical-like groups .15–.23. In each world 320–334
  features had the code taken as failing below .10, and 16–19 features were unresolved; none passed rule F. So under
  the fixed reading any contrastive-only feature (N_C ≥ 1) means "yes", and the same for N_A. Described, not a rule:
  six zero counts show false hits are rare, not absent, so a count of one or two is near what this check can resolve.

#### Runs as

- One CPU job on Run:ai (16 cores), reads only. Only aggregates come back (per-feature R², counts, settings; no subject
  ID). Writes `stage281/` (the code) and `adni/stage281/` (the score) on the cluster. The submission needs the user's
  OK.
- Noise check N runs on the PC first, on a few threads (the PC is shared with stages 277–279).
- **Submitted 20 Dec 19:18 on the user's "Submit it"** (`submit_s281.sh`: tests, n95, checksums, inputs and the dry
  run's checks passed again): `burden-s281`, one CPU job (16 cores), running from 19:19 on pod burden-s281-hnfgf;
  every module checked and imported from its expected folder; ten codes loaded (1,121 / 431 people, R_stop at steps
  8,000 / 16,000 / 8,000). `wait_s281.sh` (PID 4088387) copies back the aggregates and reads the rules.

#### Results (20 Dec 20:44; `wait_s281.sh` ran `score281.py rules`: `rules.txt`, `rules.json`, `features.png` with `features.csv`; `score.json` and the logs copied back, no subject ID)

- **The run.** `burden-s281` ran 19:19–20:44 (85 minutes) on one pod and exited 0 once (`logs/exits.txt`: no
  retry). 665 features read, 661 in the rules: four medical-history items have fewer than 50 held-out people
  (described only). FreeSurfer's table holds 253 measures, not the 254 the rules say: stage 187's count (its notes say
  253); a slip in the rules' text, nothing left out. Under the wide reader, held-out M is .285 / .233 (whole / own)
  for R_stop and .247 / .189 for ae512.
- **Gates: all pass.** R: under stage 187's own grid, R_stop's held-out M is .280704 / .232381 and ae512's
  .240432 / .184586, equal to stages 272 and 251 to six places. T (steps, seeds, stops, 1,121 / 431 people), L
  (stages 142, 146, 173 and 208's counts), N (n95 = 0) and S (no subject ID) pass.
- **Rule F's cells (661 features):** contrastive only 6, autoencoder only 1, both read 341, neither 264, unresolved 49.
- **N_C = 6 > n95 = 0: "yes: R_stop reads features that ae512 fails to read."**

  | feature (family; held out) | R_stop: read (T1 / FLAIR; seeds 42 / 1 / 2) | ae512: read (T1 / FLAIR; seeds) | Δ [95%] | twin | image |
  |---|---|---|---|---|---|
  | left superior longitudinal fasciculus FA, `fa_slf_l` (white matter; 346) | .185 (.197 / .176; .20 / .19 / .17) | .098 (.045 / .134; .09 / .10 / .10) | +.087 [.039, .138] | .070 | .067 |
  | right temporal pole thickness, ST119TA (FreeSurfer whole; 272) | .154 (.149 / .159; .14 / .15 / .16) | .076 (.084 / .059; .09 / .07 / .08) | +.078 [.016, .129] | .047 | .055 |
  | mid-anterior corpus callosum, ST4SV (own part; 272) | .122 (.139 / .106; .12 / .11 / .12) | .047 (.059 / .044; .05 / .04 / .06) | +.074 [.040, .106] | −.003 | .043 |
  | right lateral occipital volume, ST94CV (own part; 272) | .133 (.164 / .103; .13 / .11 / .16) | .063 (.079 / .042; .06 / .06 / .07) | +.070 [.005, .124] | .008 | .024 |
  | right thalamus, ST120SV (own part; 272) | .143 (.152 / .125; .14 / .12 / .15) | .074 (.122 / .026; .07 / .06 / .09) | +.069 [.002, .117] | .042 | .099 |
  | left paracentral thickness, ST43TA (own part; 272) | .124 (.112 / .129; .11 / .12 / .13) | .073 (.071 / .071; .07 / .06 / .08) | +.051 [.010, .087] | .034 | .054 |

  - "Read" is the seeds' median of the view-averaged held-out R². "Twin" is ae512's untrained network (seeds'
    median); "image" is the scan's 64 principal components.
  - The twin reads all six below .10, so in the rules' words **the untrained network does not read it; contrastive
    training put it in.** ae512's training also lifted each above the twin (by .03–.06), less far.
  - By family: FreeSurfer whole 1, own parts 4, white matter 1. None among cognition and diagnosis, prognosis, fluids
    and PET, vascular and person, or the hippocampal subfields.
- **N_A = 1 > n95 = 0: "yes: ae512 reads features that R_stop fails to read":** the right insula's volume as an own
  part (ST130CV; 272 held out). ae512 .136 (T1 / FLAIR .186 / .087; seeds .12 / .14 / .14), R_stop .085
  (.105 / .067; .09 / .09 / .08); Δ −.051 [−.094, −.002]; twin .037, image .070. The untrained network does not read
  it; the autoencoder's training put it in. Its Δ is the third lowest of the 661.
- **For the user's question (described counts).** ae512 fails 309 features (below .10). R_stop reads 45 of them at
  .10 or more: 6 under rule F, and 39 unresolved (short of the margin, the interval or the seeds). The reverse: R_stop
  fails 275; ae512 reads 11 of them at .10 or more, 1 under rule F, 10 unresolved. The largest unresolved gaps
  (`rules.txt`) are .042–.050: subcortical grey matter as an own part .126 vs .077, left insula thickness .142 vs
  .095, right retrolenticular internal capsule FA .135 vs .089, left precuneus area as an own part .128 vs .083, right
  uncinate MD .130 vs .086.
- **Per family (described):**

  | family | features | ae512 fails | R_stop fails | contrastive only / autoencoder only / both / neither / unresolved | mean read, R_stop / ae512 | median Δ where both read |
  |---|---|---|---|---|---|---|
  | FreeSurfer whole | 253 | 59 | 52 | 1 / 0 / 186 / 44 / 22 | .235 / .203 | .037 |
  | FreeSurfer own parts | 253 | 204 | 185 | 4 / 1 / 47 / 183 / 18 | .078 / .069 | .017 |
  | cognition and diagnosis | 12 | 1 | 1 | 0 / 0 / 11 / 1 / 0 | .201 / .160 | .040 |
  | prognosis | 3 | 3 | 3 | 0 / 0 / 0 / 3 / 0 | .007 / .005 | – |
  | fluids and PET | 13 | 9 | 8 | 0 / 0 / 4 / 8 / 1 | .104 / .078 | .032 |
  | white matter | 101 | 20 | 15 | 1 / 0 / 80 / 14 / 6 | .276 / .232 | .046 |
  | vascular and person | 12 (of 16 read) | 9 | 9 | 0 / 0 / 3 / 9 / 0 | .117 / .109 | .038 |
  | hippocampal subfields | 14 | 4 | 2 | 0 / 0 / 10 / 2 / 2 | .138 / .121 | .020 |

- **Plain explanations, applied (described):**
  1. **Noise.** n95 = 0, so six is above what the check let through. Single features are less firm than the count:
     four of the six intervals start within .02 of zero.
  2. **Picking by ae512's low read.** The noise check picked the same way and let none through.
  3. **R_stop reads more of almost everything.** It reads more on 73% of the 661 features (87% of the 397 that
     either code reads at .10 or more). Δ's interval is above zero on 128 features and below zero on 10. Median Δ is
     +.017 over all, +.030 over FreeSurfer whole, +.005 over own parts and +.033 over white matter. The six
     contrastive-only Δs sit at the 81st–93rd percentile of all Δs. The largest leads are on features ae512 already
     reads: the fourth ventricle .721 vs .479 (own part .683 vs .447), white-matter hypointensities .544 vs .381 (own
     part .368 vs .175), posterior corona radiata MD .497 vs .304 (right) and .459 vs .286 (left), the third
     ventricle as an own part .393 vs .239, cortical white matter as own parts .28–.30 vs .13–.17. Hippocampus and
     amygdala read .44–.47 vs .34–.37, entorhinal thickness .24–.28 vs .14–.17. **A post-hoc reading, not a rule:**
     the six are where this broad lead carries a feature over ae512's .10 bar, not a separate kind of feature.
  4. **The reader's grid.** In every fit the kernel step took its largest gamma (share 1.00 for both codes, .98–1.00
     for the twin), mostly with its largest alpha (.74–.88 of the trained codes' fits). That is its sharpest and most
     shrunk setting, which adds almost nothing on new people. So all 661 features carry plain explanation 4's mark,
     and the reads are in effect the ridge stage's: kernel minus ridge is +.0001 at the median, at most +.028 (R_stop)
     and +.026 (ae512), and above .01 for 3% / 2% of features. The ridge penalties are off their ends (at most 6% of
     fits at the top). A larger gamma or alpha could only add less, and the smoother settings were on the grid and
     not taken. Described: the bar and margin applied to the ridge reads give the same 6 and 1.
  5. **Curvature.** So "fails" means no ridge read of .10 on these held-out people. Content a code holds only in a
     curved form would be missed for both codes.
  6. **The pipeline.** R_stop and ae512 differ in the loss, the moves, the batches, the optimizer and the stopping.
     This stage cannot say which puts the six in.
  7. **Memorisation.** The rules read held-out people. On all people (R_stop / ae512): SLF FA .194 / .124, temporal
     pole .156 / .130, corpus callosum .068 / .037, lateral occipital .113 / .065, thalamus .156 / .098, paracentral
     .105 / .071. R_stop's lead holds; for the corpus callosum both codes read less on all people than on held-out
     ones.
  8. **Acquisition.** Five of the six are FreeSurfer measures, read without the scanner adjustment (as stage 187 read
     them); the SLF's FA is adjusted. For the five, a scanner difference that one code carries more is not ruled out.
  9. **The views.** Two of the six are read above .10 by one of ae512's views: the right thalamus by T1 (.122; FLAIR
     .026) and the SLF's FA by FLAIR (.134; T1 .045). ae512 reads the other four below .10 in both views
     (.042–.084). R_stop's T1 reads the insula at .105.
  10. **Seeds.** Rule F's seed condition holds for all six. R_stop's three seeds agree within .05 on each, seed 1
      (stopped at 16,000 steps) included.
- **Clinical labels (described).** Of the 155 clinical labels in the rules, 113 are within .05. R_stop leads by more
  than .05 on 42: 38 white-matter labels, ADAS-13 (.344 vs .275), FAQ (.256 vs .167), MMSE (.196 vs .144) and RAVLT
  immediate (.254 vs .203). ae512 leads by more than .05 on none. ae512 reads every cognition label but GDS above .10,
  so none of them can be contrastive only. Fluids and PET: entorhinal tau PET .163 vs .123 (both read); GFAP .117 vs
  .075 (unresolved: Δ .041, under the margin); p-tau217 .093 vs .055 and Centiloid .096 vs .068 (neither). Neither
  code reads prognosis (the two slopes, conversion).
- **Against the expectation.** N_C = 6 is below the expected 10–30, still "yes". Four are own parts, as expected, but
  only one is deep grey (the thalamus), and the hypointensities, where R_stop leads most, both codes read. N_A = 1 is
  in the expected 0–5, but in the insula, not the posterior fossa: there the codes are level (cerebellar cortex,
  cerebellar white matter and brainstem, Δ −.01 to +.03, intervals across zero), and R_stop leads on the fourth
  ventricle. Clinical labels: within .05 on most (113 of 155), and no contrastive-only label outside white matter, as
  expected.
- **Verdict. Yes, both ways, but few and small.** R_stop reads six features ae512 fails (Δ +.05 to +.09), and ae512
  reads one that R_stop fails. Most of the difference between the codes is a broad lead of R_stop's on features both
  read, largest for the ventricles, white-matter hypointensities and white-matter diffusion. Every read here is in
  effect linear.
- **Figure of the broad lead (20 Dec, after the results; described, drawn at the user's request):** `lead.png`
  (`plot_lead281.py`, from `features.csv`; twin `lead_family.csv`). A: each feature's lead (R_stop − ae512) against
  ae512's own read, blue where its interval is above zero (128 of 661), with the median lead and its middle half in
  bins of ae512's read (redrawn simpler at the user's request). It rises from about +.003 below ae512's .10 bar to about +.075 near .45, then
  falls for the features both read best (lateral ventricles, ae512 .80–.85). B: the median lead per family over all features
  in it (+.003 to +.037), with the share R_stop reads higher; not only those both read.
