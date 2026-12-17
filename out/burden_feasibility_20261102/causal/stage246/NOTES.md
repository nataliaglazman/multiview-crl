# Stage 246: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 246: does training on about 2.5 times as many people make the 2 mm 20-unit contrastive seeds agree more on ADNI's new subjects, keep more of what they carry in common, and read more FreeSurfer anatomy? Stage 220's recipe on ADNI's 1,121 training people plus about 1,676 AMIGO people with a T1 and a 3D FLAIR (arm B), against CV, read on ADNI's held-out people (no result of this stage exists; rules written 17 Dec 2026 from 09:35, before any of this stage's code; desktop session 9fa814cf; after an AMIGO survey the user said "let's do step 1")

- **Why.**
  - **Stage 233:** halving the training people (1,121 → 560) lowers agreement on the 431 new subjects (a_new −.160)
    and the content both scans show that another seed reproduces (s −.201), even at equal passes per person (−.132).
    Its rule reading: the number of subjects limits what the seeds share.
  - **Described there, after its results:** the share of a seed's T1–FLAIR-shared content that another seed
    reproduces (s / w) is level (.756 against .760). Halving shrank what each code carries over to new people
    (w .476 against .738), not the share the seeds agree on. FreeSurfer anatomy barely moved (whole −.013 held out,
    own parts .000).
  - **Stage 240:** the part each seed holds alone carries anatomy. The three seeds joined read +.030 more of
    FreeSurfer's whole table and own parts than one seed (rule J "adds", margin .01); the part the seeds reproduce
    reads what one seed reads (rule K "keeps").
  - **Open:** past 1,121 people, does the share each seed holds alone shrink, or is it set by the objective? ADNI has
    almost no more people with a 3D FLAIR (1,685 of the 1,686 in UC Davis's table are in the bank). AMIGO holds a T1
    and a 3D FLAIR in one session for 140 ADNI people outside the bank and for 1,536 people in four other cohorts:
    SABRE 769, EPAD 456, PREVENT-AD 232, POPPY 79 (survey of 17 Dec, `HANDOFF_log.md`; counts only).
  - **The user's decisions (17 Dec, before these rules):** the lab's data agreements cover training on all four
    cohorts for this project ("Yes, all four"); preprocessing runs on the cluster ("On the cluster"); this stage's
    CPU preprocessing jobs may be submitted without asking each time ("Yes, preprocessing only"). Training and
    scoring jobs still wait for the user's OK.
  - **What the answer decides:**
    - If more people raise s / w, more data is a remedy for seed instability.
    - If s / w stays level while agreement rises, the share each seed holds alone is the objective's, not the sample
      size's, up to about 2,800 people, and joining runs (stage 240) stays the remedy.
    - Whether people from other cohorts and scanners make the code read more of ADNI's FreeSurfer table.
  - **Known before these rules:** every stage read by 17 Dec 09:35, stages 233 and 240 included, and the AMIGO counts.
- **Terms.** New subjects, a_new, s, w, a_new − s and s / w as stage 233 defines them (stage 219's measure, on the
  bank's 431 subjects outside its training split). **M** as stage 240 defines it: stage 187's readout K′,
  cross-fitted over 982 subjects (710 training, 272 held out), the seeds' median of the view-averaged kernel R²,
  averaged over the readable measures; the whole table (k = 0) and the measures' own parts (k = 5); read on the 272
  held-out subjects.
- **The people added (B's extra rows).**
  - **Each person once:** from AMIGO's `rawdata` (BIDS), the earliest session holding a T1 (`T1w`, `T1` or `MPRAGE`
    file) and a FLAIR whose largest voxel side is at most 1.6 mm in the NIfTI header, with the T1's largest side
    also at most 1.6 mm. Where a session holds several candidates of a kind, the first by file name.
  - **ADNI:** people in `ADNI_MRI`, `ADNI2_Baseline` or `ADNI3` whose roster number is not in the bank's manifest
    (1,606 people, excluded ones included). So no new subject and no held-out person can enter training. A person in
    two folders counts once (`ADNI3`'s files first, then `ADNI_MRI`'s, then `ADNI2_Baseline`'s).
  - **Cohorts:** SABRE, EPAD, PREVENT-AD and POPPY, as above.
  - **QC:** the bank's exclusion rule (`adni_bank.py`: brain-mask Dice and volumes), unchanged. Counts per cohort
    after QC are recorded here before training. The list of people stays on the cluster.
  - Nothing of these people is scored. They are training rows only.
- **Preprocessing: the bank's chain, on the cluster.**
  - Each scan: RAS; rigid `reg_aladin` on the CPU to the bank's template (`icbm_avg_152_t1_tal_lin.nii`) and
    `reg_resample`, as `longitudinal_preproc.py` runs it; BET `-f 0.5 -g 0`; SynthStrip 1.6 on BET's output.
  - Then `adni_bank.py`'s steps unchanged (N4 inside the mask, 2 mm block means, the centre 96³ box, z-scored over
    brain voxels, float16) into an extra bank whose rows are all training rows.
  - **The residual channel** uses the bank's normative model, fitted on its 1,121 training people, applied unchanged
    to the extra rows (not refitted; stage 233 kept it the same way).
- **Arm B.**
  - Stage 233's trainer copy (stage 220's recipe, V100-32GB, seeds 42, 1, 2; `--train-rows` unused) with one new
    option, `--extra-bank DIR`, that appends the extra bank's rows to the training split. Everything the trainer
    takes from the training set uses all of B's rows: training batches, code batches (each anchor and its 31 nearest,
    rebuilt every 500 steps), gauge statistics, the prediction term's whitening sample and the log's
    training-subject readouts. The validation and test splits are unchanged.
  - **50,000 steps.** The learning rate is constant (AdamW, no schedule), so the step-20,000 checkpoint is the
    20,000-step run. Exports at **20,000** (equal steps with CV: the rules) and **50,000** (about CV's passes per
    person, 2,797 / 1,121 × 20,000 ≈ 49,900: described, read one way only, as stage 233's step 10,000).
- **References.** **CV:** stage 220's three V100 seeds on the 1,121 (the rules' reference). **C:** stage 131's A100
  seeds (gate G; described). **H:** stage 233's 560-person seeds (described: with CV and B, three points of a curve).
- **Measures.**
  - **Agreement:** stage 233's scorer, unchanged in its statistics (stage 219's `recon_check.py` through stage 205's
    `seed_stability.py`), on the 431 new subjects: a_new, s, w and s / w per arm; B − CV with intervals from 1,000
    resamples of the new subjects shared by every arm.
  - **Anatomy:** stage 240's scorer (`core240.anatomy`), unchanged in its statistics: M per arm and table, and
    Δ_M = M(B) − M(CV) with its interval (seed 181's resamples) on the 272 held-out subjects.
  - **Joined seeds:** stage 240's Δ_J (J = B's three seeds side by side) and its gate S_J, and its split (S, O).
- **Margins,** from this stage's simulation (below), set before any ADNI result of this stage:
  - **m_A, m_s:** the larger of .03 and the 95th percentile of |Δ a_new| and |Δ s| between two arms drawn alike.
  - **m_R:** the larger of .02 and the 95th percentile of |Δ s / w|.
  - **m_M:** per table, the larger of .01 and the 95th percentile of |Δ_M|.
  - **Rule J for B** uses stage 240's margin (.01 both tables): same statistic, subjects and number of seeds.
- **Gates.** If any fails, nothing is read.
  - **G (the scorers):** C's a_new and s reproduce stage 219's (.658262, .565616) within .002, and C's M reproduces
    stage 240's (whole .186154, own .093520) within .002.
  - **P (the route):** 20 ADNI training people held both in AMIGO's `ADNI3` folder and in the bank, taken through
    the cluster chain from AMIGO's files, reproduce their own bank rows: in each view, each of the 20 correlates
    (over brain voxels) best with its own bank row among the 20, and the median correlation is at least .90.
  - **E (the extra rows):** each B log names the extra bank's row count and sha256 recorded here before submission,
    and no extra row's person is in the bank's manifest (checked on the cluster by roster number and by cohort).
  - **T (training):** at least two B seeds trained to step 20,000 and exported, holding the same ADNI subjects in
    the same order as CV's exports.
  - **L (learning):** for every B seed, the training InfoNCE (the 50-step average) at step 20,000 is at most half its
    step-50 value (stage 222's L1).
- **Rule A (do more people raise agreement?)** D_A = a_new(B) − a_new(CV), with its interval.
  - **More people, more agreement:** D_A ≥ m_A with the interval above 0.
  - **Level:** |D_A| < m_A.
  - **More people, less agreement:** D_A ≤ −m_A with the interval below 0.
  - Anything else is described.
- **Rule R (does the share each seed holds alone shrink?)** D_R = s / w(B) − s / w(CV), with its interval.
  - **Higher:** D_R ≥ m_R with the interval above 0: the seeds agree on more of what each carries over.
  - **Level:** |D_R| < m_R.
  - **Lower:** D_R ≤ −m_R with the interval below 0.
  - Anything else is described.
- **Rule M (do more people read more anatomy?)** per table, D_M = M(B) − M(CV), with its interval.
  - **More:** D_M ≥ m_M with the interval above 0. **Level:** |D_M| < m_M. **Less:** D_M ≤ −m_M with the interval
    below 0. Anything else is described.
- **Rule J (does joining B's seeds still add?)** Stage 240's rule J on B's three seeds, per table, with its gate S_J
  and its J20 fallback: adds, adds nothing, dilutes or described, as stage 240 reads them.
- **Reading together (fixed before results).**
  - **A more, R higher: more people pin down more of each code.** The seeds agree more and share more of what they
    carry over. More data is a remedy for seed instability; rule J may add less.
  - **A more, R level: more people grow what every seed carries over, but not the share each holds alone.** That
    share is set by the objective, not the number of people, up to about 2,800. Joining runs (stage 240) stays the
    remedy.
  - **A level or less: these people do not raise agreement on ADNI's new subjects.** The plain explanations below
    come first (cohorts and scanners; passes per person).
  - **R lower:** with more people, from other cohorts, each seed keeps more of its own.
  - Rule M is read beside these, per table; rule J says whether joining B's seeds still adds.
- **Plain explanations, named before the results.**
  - **Seed noise:** three seeds per arm; the margins are the simulation's.
  - **Cohorts and scanners:** both scans of a session share their scanner, and the code keeps what both scans share,
    so it may spend units telling cohorts apart. Described: the cohort's readability from B's codes of its extra
    rows and ADNI training rows (balanced accuracy of a cross-validated kernel classifier over the five sources, with
    a permutation null), beside CV's codes of the same scans (CV never trained on them). Aggregates only.
  - **Passes per person:** by step 20,000 B sees each person about 229 times against CV's 571. B at step 50,000 is
    described one way: if it reads "more" where B at 20,000 reads level, the reading is "more people raise agreement
    at equal passes". Anything else is described.
  - **Other populations:** SABRE (a community cohort, multi-ethnic, older), EPAD and PREVENT-AD (mostly unimpaired,
    at risk of Alzheimer's disease) and POPPY (people with HIV and controls) differ from ADNI's mix.
  - **The route:** the extra rows come through the cluster chain (CPU registration), the bank's through the PC's GPU
    chain (0.3–2.5 mm apart on 16 scans, 10 Dec). Gate P checks the route; the 140 ADNI people share ADNI's scanners.
  - **The normative model** stays ADNI's 1,121 (named, as in stage 233).
- **Described.**
  - Per arm (B, B at 50,000, CV, C, H): a_new, s, w, a_new − s, s / w and P with intervals; the directions another
    seed predicts at R² ≥ .9 and ≥ .5.
  - Memorisation (stage 188's own-part drop) on the ADNI training subjects for B and CV.
  - M per table for B, B at 50,000, CV and H; for B, Δ_K and Δ_J (stage 240's rules K and J as described there).
  - The cohort readability above; the counts per cohort after QC; each run's step-20,000 and step-50,000 log lines.
- **Expectation (before results), low confidence:** rule A more (D_A about +.05; 560 → 1,121 gave +.16, but the added
  people come from other cohorts and scanners); rule R level (560 → 1,121 gave −.004); rule M level on both tables
  (560 → 1,121 gave −.013 and .000); rule J adds (about +.03). Reason: stage 233's s / w and M.
- **The simulation (PC, before the scorer; no ADNI data).**
  - Stage 240's generator (`noise240.py`: its latent content, seeds, measures and image, calibrated to C with s / w
    .758), with two arms of three seeds drawn on the same simulated subjects and measures, through the scorers'
    statistics (stage 240's `agreement_sw` and `core240.anatomy`).
  - **Null:** both arms N0, 200 draws. The margins above come from it.
  - **Checks** (100 draws each; each must read right in at least 80% of draws, else the rule is redesigned before
    the build):
    - **R:** B's three seeds share 3 of their 6 extra directions (A's draw theirs independently); rule R must read
      "higher".
    - **M:** B's three seeds carry 3 measure-bearing ("finer") directions in common in place of 3 others; rule M must
      read "more" on the whole table (own parts described).
- **Runs as:** CPU preprocessing jobs (allowed without asking), then three V100 jobs (about 26 hours each at 50,000
  steps; the user's OK first), then one CPU scoring job (the user's OK first). Only aggregates come back to the PC.
- **Status:** rules written (17 Dec, from 09:35); nothing built, simulated or run.
