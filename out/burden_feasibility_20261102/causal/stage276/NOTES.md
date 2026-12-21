### Stage 276: does training scan-only E512 on the AMIGO people as well stop it memorising, at 2 mm and at 1 mm? (training; claimed 20 Dec 16:31, rules written 20 Dec 16:43, before this stage's code or any of its runs; desktop session 0343c0f4)

The user's words: "can we also run experiments using e512 without residual and tailcode (to reduce memorisation) on the
whole AMIGO cohort, maybe on the create cluster to see how memorisation does? do it at 2mm and 1mm". Asked where, what
"the whole AMIGO cohort" means and which 1 mm network, the user chose "Keep on Run:ai", "3D FLAIR only" and "Add a fifth
convolution" (20 Dec about 16:28). The question on deleting files on CREATE was skipped; nothing moves to CREATE.

- **Why.**
  - E512 (stage 251: the recipe's InfoNCE on the autoencoder's encoder, 512 units) memorises its training people
    (stage 188's measure, below: own-part drops .44–.49). Removing its residual input channel (stage 267's arm R, "scan
    only") reduces that but leaves every seed memorised: drops .274 / .310 / .305 (rule B "less memorisation").
  - **E512 has no TailCode.** Its job passes `--pool tail` because the trainer requires it, but `--backbone ae`
    replaces the pooling with E512's flatten and one linear map (`FlatCode`). TailCode was only ever added to it as
    stage 265's arm T. So "E512 without residual and TailCode" is stage 267's R exactly.
  - On the synthetic bank, ten times the subjects removed memorising (stage 250, at equal steps; stage 259, at equal
    passes). Stage 246's 20-unit codes trained with these AMIGO people dropped .17 against .43 on ADNI alone
    (described there, at equal steps).
  - Open: does adding the AMIGO people (2.4 times the training people) stop scan-only E512's memorisation, at equal
    steps and at equal passes per person, and does 1 mm behave like 2 mm?
- **Known before these rules:** every result in HANDOFF and the stage notes by 20 Dec 16:30 (stages 188, 246, 250,
  259, 262, 266, 267, 272, 273 included; stage 274's runs had not finished); stage 246's extra-bank counts; this
  session's timings on the PC (random tensors only): one training step of E512's network at batch 32 takes .084 s at
  2 mm, .62 s at 1 mm with the fifth convolution (18 GiB peak); reading one batch from the memory-mapped bank takes
  .22 s at 2 mm and 4.5–24 s at 1 mm with the trainer's loader, .02 s and .18–.23 s with a threaded one that gives
  identical tensors. Nothing of this stage.
- **Terms.**
  - **Own part, drop, memorised share** as stage 188 defines them, with stage 266's reduction: on each 512-unit
    code's top 20 principal components (fitted on the training people), a seed's own part is what the other two seeds'
    codes do not predict. Among ADNI's 1,121 training people a person's T1 and FLAIR own parts agree; among ADNI's 431
    new people (validation 275, test 156) they hardly do. The **drop** d is the training agreement minus the new
    agreement; the **memorised share** is 1 − new / training. d* = .027 (stage 188's family-wise null).
  - **The extra rows:** stage 246's extra bank (1,565 AMIGO people with a T1 and a 3D FLAIR in one session: SABRE 722,
    EPAD 448, PREVENT-AD 230, ADNI outside the bank 98, POPPY 67), less near-duplicates (below). Training rows only;
    nothing of these people is scored.
  - **Passes:** at step t a run with n training people has seen each about 32 t / n times (batches of 32 people).

#### The near-duplicates (fixed before any of them is found)

- Stage 262 check D found at least 16 pairs of near-identical scans inside the extra bank (SABRE 14, POPPY 2; 5 of them
  byte copies) and said any later use should drop one row of each.
- **Found again here, from the images, on the cluster** (stage 262 kept only aggregates): over the voxels non-zero in
  at least half of the bank's training T1s, each 2 mm T1 row is standardized and correlated with every other extra row
  and with every ADNI bank row (all 1,552: training, validation, test). A pair with T1 r ≥ .80 is a near-duplicate
  (stage 262's pairs: .84–1.00; random nearest neighbours' 95th percentile .64).
  - Extra rows linked by near-duplicate pairs form groups; the first row of each group (bank order) is kept.
  - An extra row that is a near-duplicate of any ADNI bank person is dropped, so no new ADNI person has a twin in
    training and ADNI's own rows stay as in R.
  - The kept list (row indices) stays on the cluster; its length, digest and counts per cohort come back.
  - **Expected:** 16 within-extra pairs (the check D pairs outside ADNI), no extra–ADNI pair; about 1,549 kept rows.
- The same rows are kept at 1 mm (the 1 mm extra bank holds the same people in the same order: gate O).

#### Arms

- **Each arm is stage 267 R's job** (stage 251's E512 job with the residual channel cut): `cold`, checkpoint and
  evaluation every 2,000 steps, `--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0
  --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches 500 --code-neighbours 31
  --keep-checkpoints --backbone ae --cut-residual`, seeds 42, 1, 2, V100-32GB (R's card). Everything the trainer takes
  from the training set uses all of an arm's training rows (batches, code batches, the log's training readouts use
  ADNI's training rows as in stage 246). Validation and test splits are ADNI's, unchanged.

  | arm | resolution | network | training people | steps | read at |
  |---|---|---|---|---|---|
  | **R** (stage 267, reused) | 2 mm (`bank_n4_96`) | E512, scan only | ADNI 1,121 | 20,000 | 20,000 |
  | **A2** | 2 mm | E512, scan only | ADNI 1,121 + extra n | 48,000 | 20,000 and 48,000 |
  | **R1** | 1 mm (`bank_n4_192`) | E512 + a fifth convolution, scan only | ADNI 1,121 | 20,000 | 20,000 |
  | **A1** | 1 mm | as R1 | ADNI 1,121 + extra n (1 mm) | 48,000 | 20,000 and 48,000 |

- **Equal passes:** 48,000 is the checkpoint nearest (1,121 + n) / 1,121 × 20,000 for any n from 1,514 to 1,625. If
  the near-duplicate step leaves n outside that range, the read step is that nearest checkpoint (A2 and A1 then train
  to it), set before any run.
- **The fifth convolution (1 mm):** E512's fourth convolution repeated after it (64 → 64 channels, kernel 4, stride 2,
  padding 1, GELU), so the map is 6³ × 64 at edge 192 and the linear map is E512's size (13,824 → 512). E512's first
  four layers are unchanged in shape. R1 and A1 start from the same untrained network per seed.
- **Changes to the trainer that change no number:**
  - **The loader:** the scans of a batch are read row by row in eight threads as float16 and turned to float32 on the
    GPU. The tensors are identical to the trainer's loader (checked); 1 mm is not runnable without it.
  - **Resume:** each checkpoint also writes the optimiser, the step, the jitter generator's state and the log's
    history. A run Run:ai restarts continues from its last checkpoint instead of from step 0. Code batches are rebuilt
    at the step after every checkpoint anyway (every 500 steps from step 1). A resumed run is counted as a run and
    named in the reading.
- **R is reused** (stage 267's exports). A2 runs on the same card type. The 1 mm arms are read only against each
  other.

#### Measures

- **Memorisation:** stage 267's `memorised()` (stage 188's measure through stage 222's `memorisation.py`, on the top 20
  components), per arm and read step, seeds against their own arm's other seeds.
- **Described, no rule:** seed agreement (stage 184's top-20 a, as stage 267) and held-out FreeSurfer anatomy (stage
  187's M, whole table and own parts, as stage 267), per arm and step; A2 at every kept checkpoint's drop is not
  computed (exports at the read steps only).

#### Gates (if one fails, nothing it covers is read)

- **G (the scorer):** R's three drops reproduce stage 267's (.274 / .310 / .305 as stored: GATE_RM below) within .002.
- **C (the copy):** with the extra bank off, four convolutions and the new loader, the copy trains exactly as stage
  267's copy with R's flags on a CPU stand-in (every logged loss and every weight equal); a run stopped at a
  checkpoint and resumed equals the uninterrupted run on the CPU stand-in; at edge 192 with the fifth convolution the
  map is 6³.
- **N (near-duplicates):** among the kept extra rows no pair, and no kept row with any ADNI bank person, has T1 r ≥ .80.
- **O (the 1 mm extra bank):** it holds the 2 mm extra bank's people in the same order (`train_ids` equal), and each
  1 mm row's 2 × 2 × 2 block mean correlates best with its own 2 mm row among 200 drawn rows, median r ≥ .95.
- **E (the extra rows):** each A log names the extra bank's row count and digest and the kept list's length and
  digest recorded here before submission.
- **T (training):** at least two seeds of an arm reach the read step and export ADNI's 1,552 people in R's order.
- **L (learning):** for every seed, the training InfoNCE (50-step average) at the read step is at most half its step-50
  value.

#### Rules (stage 267's words and margins, per arm and read step)

- **Rule M (the arm alone):** **not memorised:** d < d* (.027) in every seed; **memorised:** d ≥ d* in every seed and
  the memorised share ≥ .5 in every seed; **partly:** anything else.
- **Rule B (against its reference):** Δ_B = the reference's median drop − the arm's median drop; margin .08 (stage
  188's simulation). **less memorisation:** Δ_B ≥ .08; **no difference:** |Δ_B| < .08; **more memorisation:**
  Δ_B ≤ −.08. References: A2 against R, A1 against R1, both at both read steps.
- **Reading per resolution:**
  - **"The AMIGO people stop it"** if the arm reads "not memorised" at 48,000 steps (equal passes).
  - **"They reduce it, not enough"** if not that, and rule B reads "less memorisation" at 48,000.
  - **"No help at equal passes"** if rule B reads "no difference" or "more memorisation" at 48,000.
  - At 20,000 steps (equal steps, about 0.4 times the passes) the same words are given, described as "at equal steps";
    a gain there that is gone at 48,000 is fewer passes, not more people.
- **Resolution (described):** R1 against R and A1 against A2, in drop and share; no rule, since the networks differ.
- **Plain explanations, named before the results:**
  - **Seed noise:** three seeds per arm; rule B's margin is stage 188's simulation.
  - **Fewer passes:** at 20,000 steps the A arms see each person 0.42 times as often as R; stage 267 K's trajectory
    (with the residual) rose from .08 at 1,000 steps to .3 by 7,000. Hence the equal-passes read is the rule's.
  - **Cohorts and scanners:** both scans of a session share their scanner; the extra people come from four other
    cohorts. Memorisation is read on ADNI people only.
  - **Near-twins in ADNI:** stage 262 check B's 2 train–held-out pairs are in every arm alike (stage 273 check P: they
    move no drop by .01).
- **Expected:**
  - 2 mm: A2 at 48,000 memorised or partly, rule B less memorisation (median drop .12–.22 against R's .305); at
    20,000 lower still (.08–.18), partly.
  - 1 mm: R1 memorised (stage 188's 1 mm 20-unit codes dropped .51 / .56); A1 the same pattern as A2.
  - Not "the AMIGO people stop it" at either resolution (2.4 times the people, against stage 250's ten times).

#### Constants for the code

- GATE_RM = {42: .274, 1: .310, 2: .305} to three decimals as stage 267 printed them; the gate compares the stored
  values in stage 267's `score.json` within .002.
- Runs: `adni_n4_96_codebatch_predict0_c512_48k_j3_aeenc_scanonly_amigo_s{seed}` (A2),
  `adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s{seed}` (R1),
  `adni_n4_192_codebatch_predict0_c512_48k_j3_aeenc5_scanonly_amigo_s{seed}` (A1).

#### Built (20 Dec 17:10, before any run)

- `warm.py` 7722db0a2a5e (made from stage 267's copy by `make_warm276.py`), `export276.py`
  1e1537ea7743, `job_train.sh` 1db742edb551: gate C passes
  (`check_copy276.txt`: with the extra bank off every logged loss and weight equals stage 267's copy; resumed at steps
  2, 4 and 6 equals the unbroken run; the loader equals stage 267's in 20 of 20 draws; 6³ × 64 at edge 192; exports
  equal `export228.py`'s).
- `prep276.py` 70b6a8b39472 (4 tests: near-duplicate groups, the 1 mm/2 mm block alignment of
  gate O against `adni_bank`'s own crop), `score276.py` 17f33fa548f4 (5 tests).
- Order: `submit_prep276.sh` (one CPU job, `burden-s276-prep`); `wait_prep276.sh` fetches `prep.json`, reads
  gates N and O and the kept count, and records gate E's values below; `submit_s276.sh` refuses until they are
  recorded and match `prep.json` and the cluster's kept list. Dry runs of both submit scripts pass (20 Dec 17:08);
  every earlier V100 job of stages 250–274 ran on a 32 GB card (the 1 mm network peaks at 18 GiB, batch 32).

#### Submitted

- 20 Dec 17:31 on the user's "Prep, then training": `burden-s276-prep` (CPU); `wait_prep276.sh` (PID 4024747,
  AUTO_TRAIN=1, log `wait_prep.log`) records gate E below and runs `submit_s276.sh` if the prep gates pass.
- 17:33, **gate N passes**: 16 within-extra pairs at T1 r ≥ .80 (SABRE 14, POPPY 2; T1 r .93–1.00, median .958; FLAIR
  r .85–1.00; 5 byte copies), all in separate groups of two; no extra row near any ADNI bank person; the nearest r of
  every other extra row: median .631, 95th percentile .676, largest .708. Kept 1,549 of 1,565 (ADNI 98, SABRE 708,
  EPAD 448, PREVENT-AD 230, POPPY 65); equal passes at 48,000, as expected.

#### Recorded before any training job (gate E; wait_prep276.sh, 20 Dec 18:42)

- burden-s276-prep's gates N and O pass; kept 1549 of 1565 extra rows (16 dropped); equal passes at step 48000.
- Kept list sha256 `c1a0ce69af89e7b63f43b5f6a0599cb3c7e8c9b9be86e7a34a9aded404b4dbb4`; 2 mm extra bank digest `b8d3d5ece5211bb9d68121265340370f9d246d2755870f080c39b5ebf814e4d6` (1565 rows); 1 mm extra bank digest `5d08682919d91f37e6391e9fe6b58cb42c00ac2d5c397bef337540ef70397082` (1565 rows). recorded.env holds the same values.

#### Read (21 Dec 11:57)

- Training: all nine jobs ran once each, no restarts, all on V100-32GB. A2 done 20 Dec 20:55, R1 21 Dec 00:55–01:01,
  A1 09:56–10:20. Scoring 10:24–10:35; `wait_s276.sh` read the rules at 10:37 (`rules.txt`).
- **Correction to the scoring job, not to a rule:** `job_s276_score.sh` cut each copied log line to 240 characters.
  The A arms' `extra bank:` line is 307–308 characters with its prefix, so the cut fell before the kept list's
  checksum. Gate E as coded then failed every A seed, and `rules.txt` read nothing ("seeds kept []"). Each
  `job_train.sh` had already checked the full line against `recorded.env` before writing DONE. The six full lines,
  fetched from the run logs at 11:56 (checksums and paths only), name the recorded values: the kept list in all six,
  the 2 mm digest in A2's three, the 1 mm digest in A1's three. `finals_full.txt` is `finals.txt` with those six lines
  in full (each cut line is the start of its full line); `rules_full.txt` / `rules_full.json` are the rules rerun on
  the same `score.json`. **They are the reading.** `rules.txt` is kept as the first, mistaken output.
- Gates: G passes (R's drops .2738 / .3100 / .3047 reproduced); T, L and E pass for every arm and seed (InfoNCE at the
  read step at most .028 against 1.3–4.6 at step 50).
- **2 mm: "They reduce it, not enough"** at equal passes and at equal steps.
  - A2 at 48,000: partly memorised (drops .209 / .159 / .259; shares .65 / .47 / .66); less memorisation than R
    (median .209 against .305, Δ_B +.096).
  - A2 at 20,000: memorised (drops .120 / .164 / .102; shares .63 / .54 / .55); less memorisation (median .120,
    Δ_B +.185).
- **1 mm: "No help at equal passes"**; at equal steps "they reduce it, not enough".
  - A1 at 48,000: memorised (drops .295 / .310 / .266; shares .54 / .55 / .51); no difference from R1 (median .295
    against .345, Δ_B +.050).
  - A1 at 20,000: partly (drops .151 / .183 / .148; shares .39 / .39 / .38); less memorisation (median .151, Δ_B +.194).
- Against the expectations: 2 mm as expected (A2 at 48,000 partly, median .209 inside .12–.22). R1 memorises more
  than R (median .345 against .305, described). 1 mm was expected to follow A2's pattern but did not: at equal passes
  the AMIGO people leave A1 within the margin of R1.
- Described, no rule:
  - Training longer memorises more in both resolutions. A2's median drop rises from .120 at 20,000 to .209 at 48,000,
    A1's from .151 to .295, at the same people.
  - Seed agreement moves by less than .011 everywhere.
  - Held-out anatomy (M, whole / own): R .276 / .231, A2 at 20k .278 / .243, at 48k .274 / .236; R1 .309 / .267, A1 at
    20k .316 / .275, at 48k .320 / .283. The AMIGO people cost no anatomy. The 1 mm codes read more than the 2 mm ones
    (R1 .309 against R .276 whole).

#### Later: early stopping on these runs (stage 290, 21 Dec 13:30)

- Stage 267's stopping rule on this stage's saved checkpoints (stops: A2 44,000 / 46,000 / 38,000; R1 16,000 / 10,000 /
  12,000; A1 48,000 / 48,000 / 46,000): **no help with early stopping at either resolution.** A2_stop median drop
  .224 against stage 272's R_stop .180; A1_stop .290 against R1_stop .294; all memorised (`causal/stage290/NOTES.md`).
