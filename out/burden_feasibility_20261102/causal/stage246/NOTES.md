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
  - **ADNI:** people in `ADNI_MRI`, `ADNI2_Baseline` ~~or `ADNI3`~~ [withdrawn 17 Dec about 11:25: correction 2] whose roster number is not in the bank's
    manifest (1,606 people, excluded ones included). So no new subject and no held-out person can enter training. A
    person in two folders counts once (~~`ADNI3`'s files first, then `ADNI_MRI`'s, then `ADNI2_Baseline`'s~~ [withdrawn 17 Dec about 11:25: correction 2];
    `ADNI_MRI`'s files first, then `ADNI2_Baseline`'s).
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
  - **m_R:** the larger of .02 and the 95th percentile of |Δ s / w| (for scale only since correction 3: rule R is
    described).
  - **m_M:** per table, the larger of .01 and the 95th percentile of |Δ_M|.
  - **Rule J for B** uses stage 240's margin (.01 both tables): same statistic, subjects and number of seeds.
- **Gates.** If any fails, nothing is read.
  - **G (the scorers):** C's a_new and s reproduce stage 219's (.658262, .565616) within .002, and C's M reproduces
    stage 240's (whole .186154, own .093520) within .002.
  - **P (the route):** 20 ADNI training people ~~held both in AMIGO's `ADNI3` folder and in the bank, taken through
    the cluster chain from AMIGO's files,~~ [withdrawn 17 Dec about 11:25: correction 2] (their files: the PC's stored visit-1 scans, correction 3) reproduce their own bank rows: in
    each view, ~~each of the 20 correlates (over brain voxels) best with its own bank row among the 20~~ [withdrawn 17 Dec about 15:30: correction 4] each
    person who reaches the gate-P bank (at least 2, no drawn person lost in the chain) correlates (over brain voxels)
    best with its own bank row among them, and the median correlation is at least .90.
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
  **Described only, no verdict (correction 3).**
  - ~~**Higher:** D_R ≥ m_R with the interval above 0: the seeds agree on more of what each carries over.~~ [withdrawn 17 Dec about 11:55: correction 3]
  - ~~**Level:** |D_R| < m_R.~~ [withdrawn 17 Dec about 11:55: correction 3]
  - ~~**Lower:** D_R ≤ −m_R with the interval below 0.~~ [withdrawn 17 Dec about 11:55: correction 3]
  - ~~Anything else is described.~~ [withdrawn 17 Dec about 11:55: correction 3]
- **Rule M (do more people read more anatomy?)** per table, D_M = M(B) − M(CV), with its interval.
  - **More:** D_M ≥ m_M with the interval above 0. **Level:** |D_M| < m_M. **Less:** D_M ≤ −m_M with the interval
    below 0. Anything else is described.
- **Rule J (does joining B's seeds still add?)** Stage 240's rule J on B's three seeds, per table, with its gate S_J
  and its J20 fallback: adds, adds nothing, dilutes or described, as stage 240 reads them.
- **Reading together (fixed before results).**
  - ~~**A more, R higher: more people pin down more of each code.** The seeds agree more and share more of what they
    carry over. More data is a remedy for seed instability; rule J may add less.~~ [withdrawn 17 Dec about 11:55: correction 3]
  - ~~**A more, R level: more people grow what every seed carries over, but not the share each holds alone.** That
    share is set by the objective, not the number of people, up to about 2,800. Joining runs (stage 240) stays the
    remedy.~~ [withdrawn 17 Dec about 11:55: correction 3]
  - **A more: more people raise agreement on ADNI's new subjects.** Whether the share each seed holds alone moves
    with them is described (D_R with its interval), not read (correction 3).
  - **A level or less: these people do not raise agreement on ADNI's new subjects.** The plain explanations below
    come first (cohorts and scanners; passes per person).
  - ~~**R lower:** with more people, from other cohorts, each seed keeps more of its own.~~ [withdrawn 17 Dec about 11:55: correction 3]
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
    - ~~**M:** B's three seeds carry 3 measure-bearing ("finer") directions in common in place of 3 others; rule M must
      read "more" on the whole table (own parts described).~~ [withdrawn 17 Dec about 09:47: correction 1]
- **Correction 1 (17 Dec about 09:47; after a pilot of the simulation on simulated data, before the full run, the
  scorer or any ADNI result of this stage).**
  - **The pilot** (2 draws per scenario, start 1000; not reused): under the null, D_A −.033 and −.005, D_R −.032 and
    −.019, D_M whole −.003 and −.001: two arms drawn alike differ by about .03 in agreement and in s / w, so the margins
    will sit above their floors. Check R's plant moved D_R by +.118 and +.048. **Check M's plant (3 finer directions in
    common) moved D_M on the whole table by only +.002 to +.011** (own +.001 to +.017): below the .01 floor, so the
    check could not show whether the rule sees a gain worth reading.
  - **Check M becomes:** B's three seeds all carry one of the 4 dense measure-bearing directions that no N0 seed
    carries (the content wider than the codes), in place of one anatomy-free extra. In a 6-draw pilot it moved D_M on
    the whole table by +.016 to +.028 (own +.009 to +.044): about two-thirds of stage 240's joined-seed gain (+.030),
    the size this stage should be able to see. Rule M must read "more" on the whole table in at least 80% of draws
    (own parts described). Two dense directions moved it by +.037 to +.046 (4 draws), more than the effect to check.
  - The first plan is kept as scenario `Mfine`, described only (100 draws).
  - **Unchanged:** the rules, the statistics, the floors, the null and check R.
- **Build of the preprocessing (17 Dec, 09:55–10:33; before any count of the people added and any result).**
  - **Image** `aicregistry:5000/nglazman:preproc246` (digest `sha256:3262e2cf0134…`, `docker/dockerfile`
    44dce79990d8): the official SynthStrip 1.6 image unchanged, niftyreg 1.5.78 built from the PC's source (commit
    d7e15df, CPU only) and FSL from the PC's `~/fsl` package list (`docker/fsl_spec.txt`). On three stored visit-1
    scans its registration, BET and mask equal the PC's files exactly; `extra246.py chain` on two more people (four
    scans, one thread per tool) equals them too (mask Dice 1.0, largest image difference 0). The PC cannot reach the
    registry; it was pushed through an SSH tunnel to the head node.
  - **The selection's details** (`extra246.py` 4b05140bf131, tests `test_extra246.py` pass):
    - "Earliest" by each folder's labels: ADNI_MRI `ses-M<months>`; ADNI3 and ADNI2_Baseline the session date
      (`YYYYMMDD` or `YYYY-MM-DD`); SABRE `ses-v<visit>`; EPAD and POPPY `ses-<number>`; PREVENT-AD
      `ses-<PRE|NAP><EN|BL|FU><months>` (months, then enrolment, baseline, follow-up). Labels of another form are
      skipped and counted.
    - A candidate must be a 3D image (a 4D file is skipped and counted); within a session the first qualifying file
      of each kind by name (so SABRE's `MPRAGE` before its `T1`; `T1SE` is never a T1).
    - Roster numbers have four or five digits.
  - **Gate P's 20:** bank training people (kept rows) whose two visit-1 image IDs (the bank's own scans, from the PC's
    longitudinal manifest; the list `/data/natalia/longitudinal/visit1_image_ids.csv` stays outside the repository)
    are both in one AMIGO `ADNI3` session (`desc-I<ID>` in the file name) [withdrawn 17 Dec about 11:25: correction 2]; 20 drawn with `default_rng(246)`. They go
    through the same chain and bank steps into a separate bank (`gate_p/`, never training rows). Correlations are over
    the voxels non-zero in both rows. ~~A gate-P person lost in the chain or QC fails the gate.~~ [withdrawn 17 Dec about 15:30: correction 4] A person lost in the chain fails the gate; a person the bank's QC rule drops is counted and described.
  - **Jobs** (`pre246.sh` 36e57fd9f294, `job_pre246.sh` b3a564d1394b): select (4–8 CPUs), six chain shards of 16
    workers, one bank job (16 workers), all with `--exclude-node h1 --exclude-node h2 --exclude-node h3` (the user,
    17 Dec about 10:30: "dont run it on the h nodes"); the driver reads the node each job was bound to and stops if it
    is one of them. Each job ends "stage 246 STEP DONE" or "FAILED" and exits 0.
  - **The residual:** the PC's `residual_bank.py` (fd28fa439c85, with `--frozen-from`) as a stage copy, because the
    cluster's copy predates the option (its default path is unchanged). The job checks that the frozen scales equal
    the bank's own (t1 SD .6, FLAIR .6588 in `bank_n4_96.residual.log`).
  - **Gate E's digest:** the extra bank's row count and one sha256 over the sha256s of `train_t1.npy`,
    `train_flair.npy`, `train_t1_res.npy` and `train_flair_res.npy`, in that order (`extra246.bank_digest`); the
    trainer copy prints the same pair.
  - **A person is dropped** when either scan fails a chain step (no fallback to another file or session) or the pair
    fails the bank's QC; counts per folder are recorded below before training.
  - **First chain attempt and the fix (17 Dec 10:45–11:04; before any count after the chain).** The selection
    (`burden-s246-select-r2`, done 10:42) chose 1,671 extra people: ADNI3 135 (not in the bank), ADNI_MRI 0,
    ADNI2_Baseline 0, SABRE 769, EPAD 456, PREVENT-AD 232, POPPY 79 (3 candidates not 3D; no chosen file with an
    imprecise quaternion); gate P: 433 bank training people with both visit-1 image IDs, 194 with both in one ADNI3
    session, 20 drawn. The six chain shards then failed every scan (`reg_aladin` exit −11, about 1.4 s per scan): the
    job passed relative paths while each tool runs in the scan's temporary folder, and niftyreg crashes when it cannot
    read an input (reproduced in the image on the PC; the PC's earlier checks had used absolute paths). The bank job
    then stopped on no finished person and wrote nothing. Fix (`extra246.py` 851a1df0dd98, `pre246.sh` 80acb56d45d8):
    every path made absolute (`os.path.abspath`, which keeps a symlink's name); before each shard the whole chain on
    the template itself (no person's data; files kept in `logs/selftest_<i>/` to compare with the PC's run of the same
    image); a shard is FAILED when more than half of its first 64 scans fail or more than 5% of its scans fail (a
    fault to look at, not a person). Tests (`test_extra246.py` 4b8ee63ce4f6, 12 pass on the PC and in the image) run
    the chain from relative paths with stand-in tools that refuse an unresolved path, and each stopping rule; the real
    chain in the image from relative paths, the template standing in for one person, finished (self-test and both
    scans). The failed attempt's logs and failure lists are kept on the cluster (suffix `.relative_paths`); the
    selection stands. Chains resubmitted 11:04 (`burden-s246-chain0..5-r2`).
- **Correction 2 (17 Dec about 11:25; after the chain's second attempt, before any bank row of the people added and
  any result).**
  - **What was found.** With the path fix every shard's self-test passed and the cohort scans went through, but every
    scan from AMIGO's `ADNI3` folder failed in `reg_aladin` (exit 1), and each shard stopped under its early rule (44
    to 46 of its first 64 scans failed, all ADNI3). AMIGO's ADNI3 files, in `rawdata` and in `sourcedata` alike (12 and
    7 sampled, header bytes read on the head node), carry no usable orientation: a qform of code 1 whose quaternion is
    (0, 0, 0), an identity rotation, with offsets of about (+110, +140, +400) mm, and no sform. The chain's
    `reg_aladin -nac` (the bank's setting) starts from the header origins, so image and template do not overlap. A
    big-endian 4D copy of the template (their byte order and singleton fourth dimension) goes through the whole chain
    in the image, so neither is the cause. The headers of `ADNI_MRI` (sform code 2) and `ADNI2_Baseline` (qform and
    sform code 1) are sound (6 sampled each).
  - **The ADNI people** come from `ADNI_MRI`, then `ADNI2_Baseline`; ADNI3's files are not used, and its people are
    counted as not used, with the reason (`extra246.py` b7af2f9db261, 13 tests pass). The rest of "The people added"
    is unchanged.
  - **Gate P** took its people from ADNI3, the only AMIGO folder whose file names carry the bank's image IDs, so it
    cannot run as written. The bank's manifest gives no scan date for most rows (937 of the 1,121 kept training rows
    have neither date), so the other folders' sessions cannot be matched to the bank's own scans. Gate P's source of
    files is pending the user's decision. Its people (20 bank training people, drawn with `default_rng(246)`), its
    criterion and its place are unchanged: it must pass before any training job is submitted. The selection, chain
    and bank steps go on without it (`gates.json` records P as not built).
- **The selection after correction 2 (17 Dec 11:32, job `select-r3`; file headers only, before any scan of the
  people added was processed).** 1,635 people: ADNI 99 (all from `ADNI_MRI`), SABRE 769, EPAD 456, PREVENT-AD 232,
  POPPY 79. `ADNI2_Baseline` adds no one: none of its people outside the bank and `ADNI_MRI` has a session with a T1
  and a FLAIR at 1.6 mm or finer. Against the first selection (1,671, whose 135 ADNI people all came from ADNI3),
  correction 2 costs 36 ADNI people: 99 of the 135 have a qualifying `ADNI_MRI` session, 26 are in `ADNI_MRI` without
  one, 10 are not in it. Not taken: in the bank's manifest (`ADNI_MRI` 269, `ADNI2_Baseline` 149), no qualifying
  session (`ADNI_MRI` 1,414, `ADNI2_Baseline` 687, SABRE 824, POPPY 3), 3 candidates not 3D, and ADNI3's 937 people.
  The chain restarted at 11:35 (six shards, `-r3`). Exclusions in the chain and QC: recorded when the bank is built.
- **The simulation's results (17 Dec about 11:50; the null and both checks finished, `Mfine` still running; simulated
  data only, before any B run).** The margins come from `sim246.py margins` run on the finished null and checks (to
  the scratchpad); `run_sim246.sh` writes the same command's `sim/margins.json` after `Mfine`, and a test checks the
  two are equal.
  - **Null** (200 draws): 95th percentiles |D_A| .0685, |D_s| .0673, |D_R| .0857, |D_M| whole .0042 and own .0055.
    So m_A 0.0685, m_s 0.0673, m_R 0.0857, m_M_whole 0.0100, m_M_own 0.0100 (rule M at its floors). Two arms of three
    seeds drawn alike differ by up to about .07 in agreement and .09 in s / w (the pilot's two draws suggested .03).
    Each rule reads level in at least 95% of null draws (A .95, R .95, M 1.00 on both tables).
  - **Check M passes:** rule M reads "more" on the whole table in 100 of 100 draws (own parts 90 of 100); the plant
    moved D_M by +.021 (whole) and +.025 (own) on average.
  - **Check R fails:** rule R reads "higher" in 24 of 100 draws (it needs 80); the plant moved D_R by +.054 on
    average, below m_R. By the rules, rule R is redesigned before the build; the redesign is pending.
  - **Realism** (simulated, then C): a_new .551 (.658), s .532 (.566), w .685 (.737), s / w .777 (.768), M whole
    .183 (.186), own .093 (.094).
  - Not part of any rule, read from check R: rule A read "more" in 25 of its 100 draws, where the plant moved D_A by
    +.041 on average. Rule A sees a gain of about .07 or more; the expectation above (+.05) is below that.
- **Build of the training job, scorer and submission (17 Dec 11:10–11:50; before any B run).**
  - `job_train246.sh` a4d506ec8978: one seed of B. It refuses unless gates P and E pass in `gates.json` and the GPU
    is a V100. It trains 50,000 steps keeping checkpoints, checks the log's extra-bank line, and exports step 50,000
    and step 20,000 (each export's gauge line checked). It then writes the extra rows' codes by B at 20,000 and by
    CV's model of the same seed. After preemption it trains again from step 0, or redoes only the exports if
    training had finished.
  - `export246.py` ec01e8a19a01 (`--extra-codes`), `check_export246.sh` bfd055b2e1b6 (extended to the extra codes;
    not yet run).
  - `score246.py` a7c53cd242c0, `test_score246.py` a782b0489e27 (15 tests). Its agreement is core246's calls plus the
    direction counts (a test checks they equal `core246.agreement`).
  - `job_s246_score.sh` 590c0e49c4c5 (CPU; module checks; finals; score, then rules; refuses ID-shaped strings),
    `wait_s246.sh` 6c5081f0d0d2 (`train` watches and submits nothing; `score` runs only after the user's OK),
    `submit_s246.sh` cce1d1fcc944 (V100, not the A100s or h1–h3; 16–32 CPUs, 64–128 GB).
  - Copies in `stage246/`: `batches.py` 101e156ede24, `memorisation.py` ae0cecd5ed06, `seed_stability.py`
    daf32adad324, `recon_check.py` f96c11f2fbc5, `core240.py` 9ec7c87c020c. 28 tests (scorer and preprocessing) pass
    with `stage246/` first and `stage187/` (the cluster's arrangement).
  - **Dry run** (11:49): the tests pass, the cluster's code (adni_width, stage 187's modules, panel_check,
    code_audit, extra246) and inputs (C, CV, H exports; CV's runs and logs; 1,121 training subjects) check out, and no
    stage 246 run or job exists. It fails, as expected, on:
    - the copy check (it timed out on the loaded PC; to be rerun);
    - the export check (not yet run);
    - the margins, which are not yet in `score246.py` (rule R is pending);
    - the extra bank, which is not yet built.
- **Correction 3 (17 Dec about 11:55; the user's two decisions, after the simulation's checks and before any B run
  or any bank row of the people added was read).**
  - **Rule R is described only.** Its check read "higher" in 24 of 100 draws (it needed 80): two arms of three seeds
    drawn alike differ by up to .086 in s / w, more than the planted gain (+.054). Asked how to redesign it (described
    only, or two more seeds per arm with a new simulation), the user chose "R described only". D_R is reported with
    its interval and m_R for scale. The reading follows rule A alone ("Reading together" above). Rules A, M and J,
    their margins and the gates are unchanged.
  - **Gate P's files: the bank's own visit-1 scans stored on the PC.** These are
    `/data/natalia/longitudinal/visit1/nifti`, the longitudinal project's visit 1, matched to the bank's files by
    series: 662 people, every one listed with both views in `visit1_image_ids.csv`. The user agreed to copy 20 drawn
    bank training people's raw T1 and FLAIR (40 NIfTI files, no sidecars) from the PC to the cluster for this check
    only: "Yes, copy them".
    - **The 20** are drawn on the cluster (`extra246.py gate_p_draw`, `default_rng(246)`) among the bank's training
      people (kept rows) listed with both views (433 by the first selection's count). Their IDs stay on the cluster;
      the PC reads the 20 names over ssh into memory only, to find their files.
    - **The files** go to `adni/stage246/gate_p_raw/<subject>/{t1,flair}.nii`. Each sidecar must name its kind, and
      each checksum must be equal on both sides.
    - **Processing:** the same chain (`--selection selection_gate_p.csv`, its logs named apart) and the same bank
      step into `gate_p/`, never training rows; then gates P and E are read again.
    - **Gate P's criterion and place are unchanged.** It must pass before any training job is submitted.
    - **The code:** `extra246.py` f77cbff9989d; `test_extra246.py` 7c7ec8cabeb5, whose 17 tests pass on the PC and in
      the preprocessing image; `job_gatep246.sh` 489fe30364b3 (a new script: `job_pre246.sh` is still read by running
      jobs); `gatep246.sh` b1393d6d69ae, the PC's driver, started about 12:05. It waits for `pre246.sh` to build the
      extra bank, then runs draw, copy, chain, and bank plus gates. All are CPU jobs, not on h1–h3.
  - **The scorer:** `score246.py` 0efe13b2a620 (rule R described, the reading from rule A alone, `MARGINS` recorded from the
    simulation's null) and `test_score246.py` cdd42e9f42b5. All 32 tests (scorer and preprocessing) pass in the cluster's
    module arrangement.
- **The chain and the bank step's first try (17 Dec 11:35–13:48; before any bank row of the people added was read).**
  All 3,270 scans of the 1,635 people went through the chain with no failure: the six shards finished 13:10–13:41,
  with ~~344~~ 338 scans already finished in the second attempt and skipped [corrected 17 Dec about 14:55: the six shards' skipped counts sum to 338]. The bank step (`burden-s246-bank-r2`, 13:41)
  then failed in N4: the multiview-crl image has no SimpleITK. Stage 227 met the same failure; the bank's own N4 used
  SimpleITK 2.5.8 from the user site on /nfs (`PYTHONUSERBASE=/nfs/home/nglazman/.pyuser/py312`). The step stopped
  before it wrote a manifest, and its arrays are rewritten from the start. Both bank steps now set that user site and
  check the import: `job_pre246.sh` 293824d9e4fc, `job_gatep246.sh` 47887aa92c39. `pre246.sh` was relaunched at
  13:47; select and chain read DONE, and its copy step replaced the cluster's `extra246.py` with f77cbff9989d.
  `burden-s246-bank-r3` (13:48) imports SimpleITK 2.5.8. `gatep246.sh` was relaunched behind it.
- **The user's OK to submit training (17 Dec about 12:15).** Asked "Submit the three stage 246 training jobs on Run:ai
  once gate P and every check pass?", the user answered "Yes, once checks pass". `submit_s246.sh` sends the three V100
  jobs (`burden-s246-b-s{42,1,2}`, not on the A100s or h1–h3) only once all of these hold:
  - `sim/margins.json` equals `score246.MARGINS`;
  - the copy check and the export check pass;
  - gates P and E pass;
  - gate E's pair (rows, sha256) is recorded here and in `score246.GATE_E`;
  - the final dry run passes.
  Scoring still needs its own OK.
- **The simulation's last part and the slow PC checks (17 Dec 12:20–14:22; simulated data and stand-ins only, before
  any B run).**
  - The simulation ended 12:20. `sim/margins.json` equals `score246.MARGINS`, and the scorer's tests pass against it.
  - **Copy check** (12:21–12:56): CHECK COPY PASSES for the copy 474470bd8d39 against stage 233's efd1949e6324, on a
    stand-in of 40 main and 24 extra training rows and 32 validation rows:
    - without the option, the copy trains exactly as stage 233's (largest difference 0; the reports are equal);
    - with it, training equals one bank in the joined order (largest difference 0), and the log and report name the
      row count and digest;
    - every training row of both banks is read, and besides them only validation rows;
    - it refuses an extra bank with no residual, with rows of the bank's own training split, or with a missing array.
  - **Export check** (12:56–14:22): EXPORT PATH PASSES.
    - The step-50,000 and step-20,000 exports each carry one all-rows gauge line, and their codes are finite and on the
      main bank's subjects.
    - A run without the option exports identically through `export246.py` and `export233.py` (difference 0).
    - The extra codes equal each run's own export on the training rows (difference 0).
  - **`Mfine`, described only** (100 draws; check M's first plan, finer directions B's seeds share):
    - rule A reads "more" in 9 draws (level 90); rule R reads "higher" in 7;
    - rule M reads "more" on the whole table in 5 draws, on the own parts in 48;
    - mean D_A +.023, D_s +.021, D_R +.031;
    - D_M whole +.006 (−.0004 to +.0125), own +.010 (+.0006 to +.032).
    So a gain held only in finer shared directions would rarely show on the whole table at m_M .01, and would show on
    the own parts about half the time. No rule reads from it.
  - **Submission check fixed** (before any B run). `submit_s246.sh` required every check of the simulation to pass.
    Check R fails (.24), and correction 3 made rule R described only. The script now requires check M alone and prints
    check R's rate: 8dc27a1ab114.
- **The extra bank (17 Dec 13:48–14:49, job `burden-s246-bank-r3`; counts only, before any B run).**
  - 1,635 people selected, none unfinished, **1,565 kept**. The bank's own rule dropped 70: T1/FLAIR brain-mask Dice
    below .90, or a brain mask under 300 mL.

    | cohort | finished | dropped | kept | median Dice |
    |---|---|---|---|---|
    | ADNI (`ADNI_MRI`) | 99 | 1 | 98 | .961 |
    | SABRE | 769 | 47 | 722 | .955 |
    | EPAD | 456 | 8 | 448 | .970 |
    | PREVENT-AD | 232 | 2 | 230 | .970 |
    | POPPY | 79 | 12 | 67 | .956 |

  - Every drop is by Dice; one SABRE person (Dice .32) also has a FLAIR mask of 269 mL. Most drops sit at .85–.90; 14
    are below .85 and 4 below .80. POPPY's 10th percentile of Dice is .866 (the others .91–.95), hence its larger
    share. The largest brain volume the bank's grid cuts off is 2.7 mL.
  - **Gate E passes:** 1,565 rows, sha256 6e02663d2a6286577d10883c8053316e8f1197414d304dcba6652208c975cf5d over the four
    arrays (T1, FLAIR, their residuals). The 98 ADNI rows are none of the bank's manifest people, and no row comes from an
    unknown folder. The pair is recorded in `score246.GATE_E`. The trainer prints it through the same `bank_digest`, so
    each B log must name exactly this pair.
  - B trains on 1,121 + 1,565 = 2,686 rows, 2.4 times CV's 1,121.
  - `score246.py` is now 3e6203b7446d: only `GATE_E` changed from 0efe13b2a620. All 32 tests pass.
- **Gate P fails by its rule (17 Dec 14:52–15:13; before any B run). Training is not submitted:** the user's OK
  was for once every check passes.
  - **The run.** The draw job ran 14:54. The 40 files were copied 14:57, checksums equal on both sides. The chain had
    no failure. The bank step kept 19: one person was dropped by the bank's QC rule (T1/FLAIR mask Dice .877 < .90).
    By the written rule ("A gate-P person lost in the chain or QC fails the gate"), **gate P fails**.
  - **The rest of the criterion holds on the 19:** own-best 19 of 19 in both views; median own correlation T1 .971
    (minimum .937) and FLAIR .977 (minimum .574); median correlation with other people T1 .511, FLAIR .400.
    Gate E passes again (1,565 rows, the recorded sha256).
  - **Diagnosis** (after the failure; unnamed numbers computed on the cluster, nothing per person on the PC):
    - All 20 drawn people match their bank rows by roster number. Mask volumes agree within 11.4 mL.
    - T1/FLAIR mask Dice agrees within .02 of the bank's own route for 19 people (median .969 on both routes). The
      dropped person's masks are the same size on both routes (+9.0 and −0.5 mL), but their Dice is .877 here
      against .953 in the bank: the cluster route aligned that pair worse.
    - The bank's own route dropped 54 of 1,606 people (3.4%) by the same rule; the cluster route dropped 70 of 1,635
      (4.3%).
    - FLAIR agreement: 13 of 19 at .967 or above, 4 at .889–.911, and 2 at .574 and .588. Those two have T1 at .963
      and .980, and normal masks and Dice.
    - The two low FLAIRs are not mirrored: mirroring the bank row along any axis lowers the correlation.
    - Neither version is unusual. Against the mean bank FLAIR of 14 other drawn people, the re-processed and bank
      versions read .399 and .376 for one person, .519 and .542 for the other; the controls read .47–.56.
    - Whole-voxel shifts: the .889 rises to .971 at one 2 mm voxel; the .588 rises to .695 at two voxels (4 mm); the
      .574 barely moves (.581).
    - So most of the shortfall is alignment differences between the two routes (the 10 Dec comparison found 0.3–2.5
      mm), each of which aligns T1 and FLAIR to the template separately (stages 224 and 227). One case stays
      unexplained: a rotation, or a different acquisition. The bank's source files keep no acquisition time, so
      provenance cannot be checked.
  - **A design flaw.** The rule that a person lost in QC fails the gate was not simulated. If 1–4% of people who pass
    QC on one route fail it on the other, all 20 pass only 44–82% of the time.
- **Correction 4 (17 Dec about 15:30; the user's decision after gate P failed, before any B run).** Asked "Correct
  gate P (count QC losses instead of failing on them), then submit the 3 training jobs?", the user answered "Correct
  and submit".
  - **Why.** Gate P checks the route: whether the cluster chain reproduces the bank's rows. A person the bank's QC rule
    drops shows the route aligned that pair worse. The same rule drops such people from the extra bank, at a similar
    rate (4.3% against the bank's own 3.4%). The clause that any such loss fails the gate was never simulated, and it
    fails a sound route by chance in 18–56% of draws (above).
  - **Gate P becomes:**
    - no drawn person is lost in the chain;
    - at least 2 people reach the gate-P bank, so that "best among them" compares something;
    - in each view, each of them correlates best with its own bank row among them;
    - the median correlation is at least .90.
    People the QC rule drops are counted and described (`lost_qc` in `gates.json`, with their Dice).
  - **Unchanged:** the draw, the files, the correlations, the .90, and every other rule, margin and gate. Nothing is
    redrawn or reprocessed. `gates.json` is recomputed on the cluster from the same gate-P bank.
  - By this criterion, gate P passes on the run above: 19 reached its bank, 1 was lost to QC, own-best 19 of 19,
    medians .971 and .977. The recomputation must confirm it before submission.
  - **The code:** `extra246.py` 4a3cecda7629 (`gate_p` corrected; `gates.json`'s P adds `drawn`, `lost_chain`,
    `lost_qc`, `lost_qc_dice`); `test_extra246.py` 8ed7f39bc0b0 (a test of the corrected criterion: a QC loss counted;
    a chain loss, a swapped row or fewer than 2 people fail). It and `test_score246.py` pass, 33 tests.
    `job_gatep246.sh` 7177da1bcaea adds a `gates` step; `gates246.sh` 0291e4c8f8d2 copies the code, runs it as
    `burden-s246-gatep-gates` (CPU, not h1–h3; 15:35), and keeps the earlier `gates.json` beside it.
- **Gates recomputed and training submitted (17 Dec 15:35–15:40; the user: "Correct and submit").**
  - `burden-s246-gatep-gates` (dgx1-a, 15:36) kept the earlier `gates.json` as `gates.json.before_correction4`.
    **Gate P passes** by correction 4: 20 drawn, none lost in the chain, 1 lost to QC (Dice .877), 19 compared,
    own-best 19 of 19 in both views, medians T1 .971 and FLAIR .977. Gate E passes with the recorded pair.
  - Afterwards the time in two script comments was corrected (16:00 to 15:30): `job_gatep246.sh` a2e9ac6a35a9 (the
    cluster's copy equal), `gates246.sh` 294a9c3010d7. Neither change touches what ran.
  - **The final dry run passed:**
    - the tests;
    - the margins equal `sim/margins.json`, check M passes, check R described;
    - gates P and E pass, with E's pair equal to `GATE_E`;
    - the copy and export checks;
    - the module and cluster code checksums and the inputs.
  - **Submitted 15:40:** `burden-s246-b-s42`, `-s1` and `-s2`.
    - Each job uses the multiview-crl image, 1 GPU, 16–32 CPUs and 64–128G, and excludes the four A100 nodes and
      h1–h3. Logs go to `adni/logs/stage246_B_s{seed}.log`.
    - `job_train246.sh` refuses unless gates P and E pass and the GPU is a V100.
    - About 26–28 hours each. `wait_s246.sh train` watches them (`wait.pid`).
    - Scoring needs the user's OK.
  - **Started:** all three on Tesla V100-SXM2-32GB (15:40–15:41). Each trainer log names exactly gate E's pair:
    "extra bank: 1565 rows from out/burden_feasibility_20261102/adni/stage246/extra/bank (sha256 6e02663d…); training
    set 1121 + 1565 = 2686 rows, order seed 246". This is the line the job checks at the end. Step 1,100 at 16:22,
    about 30 steps a minute, so roughly 28 hours.
- **Early read at step 20,000 (17 Dec about 16:35; the user: "Read step 20k early"; before any B result).** The
  rules read B at step 20,000; step 50,000 is described. The V100 runs reach step 20,000 at about 02:00 on 18 Dec,
  about 16 hours before they finish. An A100 copy was considered and dropped: this recipe runs only about 10% faster on
  an A100 (stage 131's 1.59–1.71 s/step against stage 220's 1.79–1.88), and it would need C as its reference.
  - **The export.** Once all three B logs pass step 20,500 with `model_20000.pt` kept, one CPU job
    (`burden-s246-early`, `job_early246.sh`) builds each seed's step-20,000 export as `job_train246.sh` builds it at
    the end:
    - the folder `runs/<B>_step20k` holds the run's `report.json` (already holding its arguments and extra-bank record)
      and `model_20000.pt` as `model.pt`;
    - the same `export246.py` calls make the export and the extra codes of B and of CV's model.
    It writes to the paths the scorer reads, and keeps frozen copies in `exports_20k_early/` and `extra_codes_early/`.
    The trainer copy loads only the run's arguments and the checkpoint, so the export is the one the end of training
    makes.
  - **Scoring** (on the user's OK) runs `job_s246_score.sh early` into `adni/stage246/early/`. Step 50,000 reads
    "missing; not read".
  - **The early read's verdicts are the stage's verdicts for rules A, M and J.** At the end of training, the job
    exports step 20,000 again. A check compares those codes with the frozen early copies:
    - if any code differs by more than 1e-4, the early read is withdrawn and the final exports are scored in its place;
    - the final scoring (`adni/stage246/`, its own OK) adds step 50,000 (described) and otherwise checks the early read.
  - Nothing in the rules, margins or gates changes.
  - **The code:** `job_early246.sh` c7249e4bd6d0. `job_s246_score.sh` 8e53ccdd63b6 adds the `early` mode; the final mode
    is unchanged. `early246.sh` b8b3c83fd7d6 runs on the PC (`pre/early.pid`, started 16:40). It waits for step 20,500
    and runs the export job. It scores only if `pre/early_score_ok` holds the user's OK, then copies the aggregates to
    `causal/stage246/early/` and reads the rules again on the PC. Steps at 16:40: 1,750, 1,650 and 1,650, so step
    20,500 comes at about 02:30 on 18 Dec.
  - **The user's OK to score the early read (16:42):** "Yes, score overnight". It is recorded in
    `pre/early_score_ok`, so the driver scores once the exports are made.
- **The early read at step 20,000 (scored 18 Dec 06:40; aggregates in `causal/stage246/early/`).**
  - **The run:** all three B logs passed step 20,500 by 04:33. The export job `burden-s246-early` ran on dgx1-b, 04:35–06:31
    (sha256 prefixes in `pre/early.log`). The scoring job `burden-s246-score-early` ran there 06:34–06:40. Every
    file came back with no line shaped like a subject ID. The PC re-read the rules and got the same `rules.txt`.
  - **Gates:** G, P, E, T and L pass. L: training InfoNCE 9.17–9.39 at step 50, .063–.064 at step 20,000.
  - **Rule A: more people, more agreement.** D_A = +.079 [+.071, +.090] (m_A .0685): B .740, CV .661.
  - **Rule R (described only):** D_R = +.030 [+.015, +.041] (m_R .086 for scale): B .791, CV .760.
  - **Reading:** more people raise agreement on ADNI's new subjects. Whether the share each seed holds alone moves is
    described (D_R above).
  - **Rule M, whole table: level.** D_M = −.003 [−.012, +.006]: B .1792, CV .1825.
  - **Rule M, own parts: less.** D_M = −.023 [−.039, −.008]: B .0708, CV .0934.
  - **Rule J, both tables: adds** (gate S_J passes). Whole Δ_J +.027 [+.016, +.035] (B joined .2058; the raw image
    reads .1974). Own Δ_J +.020 [+.009, +.030] (B joined .0910).
  - **Step 50,000:** missing; not read (by design).
  - **Described:**
    - s +.106 [+.095, +.119] (B .668, CV .561; m_s .067). Directions another seed predicts at R² ≥ .9: B 7.5, CV 5.0.
    - Memorisation (stage 188's own-part drop, ADNI training subjects): B +.15 to +.18 (memorised share .39–.50);
      CV +.42 to +.44 (.68–.75). B's own parts on training subjects start lower (.37–.39 vs .58–.62).
    - Cohort readability (5 sources, chance .20): B T1 .559, FLAIR .545; CV, which never saw these scans, T1 .553,
      FLAIR .505.
    - Own parts by arm: CV .093, C .094, H (half the people) .093, B .071. Going from 560 to 1,121 people left them
      level; going to 2,686 lowers them.
    - Expectation (before results): A about +.05 (got +.079); M level on both (own parts read less); J adds about
      +.03 (got +.027 / +.020).
    - Training log, B seed 2 at step 20,000: top-1 among new subjects .389 (training .424) through the running gauge,
      but .962 recalibrated. Seeds 42 and 1 read .807 and .856. The exports recompute the gauge over all training rows
      (checked by `GAUGE`), so the scores do not use the running gauge. Described only.
  - **Post-hoc leads (not rule readings):**
    - B sees each person about 229 times by step 20,000; CV sees each 571 times. Step 50,000 (about 572 times) will
      show whether "own parts less" is a matter of passes per person.
    - Other plain explanations, not yet separated: the added people are other cohorts and scanners, and the units may
      spend capacity on what those people share; the anatomy table is ADNI's own measures.
  - **Still to do:** compare the end-of-training step-20,000 export with the frozen early copies (withdraw the early
    read if any code differs by more than 1e-4). Score step 50,000 (described), on its own OK.
  - **The user's OK for the rest (18 Dec about 07:00):** asked "Score step 50,000 and check the early exports when
    training ends?", the user answered "Yes, when it ends". `final246.sh` 33cda005ef3c (PC, `pre/final.pid`, started
    07:17):
    - it waits for `wait_s246.sh train` to end;
    - it runs `job_compare246.sh` 0fe2f3058846 (CPU job `burden-s246-compare`), which compares every array of each
      seed's export and extra codes with the early copies. Keys, shapes and text must be equal, and numbers within
      1e-4. It writes `compare_early.json`: stands, withdrawn, or stands where checked (a seed that did not finish is
      unchecked, not withdrawn);
    - with at least two seeds done, it runs the final scoring (`job_s246_score.sh`, job `burden-s246-score-final`)
      and re-reads the rules on the PC. `wait_s246.sh score` is not used: its check for an existing job also matches
      `burden-s246-score-early`.
    - Named before the check: the early exports ran on a CPU, and the end-of-training ones run on the V100. Float
      differences between the two are possible. The 1e-4 rule stands as written, and the largest difference is
      reported either way.
    - Steps at 07:15: 28,000, 24,500 and 26,500. Training should end at about 19:30 (s42), 21:00 (s2) and 23:30 (s1),
      with each export about an hour after that.
- **Interim read at step 40,000 (written 18 Dec 17:05, before any step-40,000 export or result; the user, asked
  whether a checkpoint could be exported early and tested: "Yes, step 40k").** Described only: it is no rule reading
  and changes no verdict. The verdicts stay with step 20,000 (above); step 50,000 is read tonight by `final246.sh`.
  - **Why step 40,000.** It is the newest checkpoint all three B seeds keep (at 16:50: s42 46,000, s2 42,000, s1
    40,000). By then B has seen each person about 458 times (229 at 20,000, about 572 at 50,000; CV 571). It is a
    third point for the post-hoc lead above: whether "own parts less" (−.023 at step 20,000) shrinks as passes rise.
  - **What is read.** `score246.py` unchanged, with step 40,000 in the slot of step 50,000 (arm `B50`, contrast `M50`).
    So in this read's `rules.txt` every "STEP 50,000", `B50` and `Δ_M50` means step 40,000; `summary.txt` (PC) says so.
    Arm B (the rules' arm) is this morning's frozen step-20,000 exports (`exports_20k_early/`, sha256 prefixes as in
    `pre/early.log`), so its lines must come out as `early/rules.txt`'s.
  - **Gate I.** Rules A, M and J and the step-20,000 described lines of this read equal `early/rules.txt`'s, else
    nothing of the interim read is quoted.
  - **Kept apart from the final pipeline.** The job reads only `model_40000.pt` and the frozen early copies, through a
    folder of links (`adni/stage246/interim40k/root`), and writes only `adni/stage246/interim40k/` and
    `adni/runs/<B>_step40k/`. It touches nothing `final246.sh`, `job_compare246.sh`, `job_s246_score.sh` or the
    training jobs read or write.
  - **The run.** `job_interim246.sh` (CPU job `burden-s246-interim40k`, not on h1-h3): for each seed the export as
    `job_early246.sh` makes it (the gauge over all 2,686 training rows), no extra codes (the cohort readability reads
    step 20,000's), then the scoring and the rules. `interim246.sh` on the PC submits it, waits, copies back the
    aggregates (each checked for anything shaped like a subject ID) to `causal/stage246/interim40k/`, re-reads the
    rules on the PC, checks gate I and writes `summary.txt`. Expected: about 30 minutes of export and 6–10 of scoring.
- **End of training: the check and step 50,000 (18 Dec 22:26–22:38; aggregates in `causal/stage246/`).**
  - All three seeds reached step 50,000 and finished (DONE by 22:26). `burden-s246-compare` and
    `burden-s246-score-final` ran on dgx1-a. The PC re-read the rules and got the same `rules.txt`.
  - **The early read stands** (`compare_early.json`). Every array matches in keys, shapes and text. The largest
    difference is 9e-6 to 1.5e-5 (V100 against CPU), against a 1e-4 rule, with codes up to about 7 in size.
  - **The final rules equal the early read's** (`diff early/rules.txt rules.txt` adds only B at 50,000): A more,
    M whole level, M own less, J adds on both tables.
  - **Step 50,000, described** (read one way only; B at 20,000 already reads "more", so the step-50,000 line has no
    verdict):
    - D_A +.078 [+.068, +.087]; s +.111; D_R +.035 [+.017, +.045]. Directions another seed predicts at R² ≥ .9: 6.5.
    - M whole .1892 (Δ +.007 [−.003, +.017]). M own .0776 (Δ −.016 [−.029, −.000]).
    - Training InfoNCE .035–.039. Through the running gauge, top-1 among new subjects is .878, .436 and .585 for seeds
      42, 1 and 2. Recalibrated, it is .978, .960 and .980. The exports recompute the gauge, as before.
  - **Post-hoc lead (passes per person):** at about CV's passes per person, the own parts still read below CV (−.016
    against −.023 at 20,000). So passes per person explain at most about a third of the gap. The other plain
    explanations (other cohorts and scanners, ADNI's own anatomy table) are not separated.
- **Runs as:** CPU preprocessing jobs (allowed without asking), then three V100 jobs (about 26 hours each at 50,000
  steps; the user's OK first), then one CPU scoring job (the user's OK first). Only aggregates come back to the PC.
- **Status:** rules written (17 Dec, from 09:35); correction 1 (about 09:47) after the simulation's pilot; the simulation runs on the PC (from 09:49); preprocessing built (above), started 10:33; first chain attempt failed on relative paths, fixed and resubmitted 11:04 (CPU jobs on the cluster, not h1–h3); trainer copy and export built; correction 2 (11:25: ADNI3 unusable, gate P's source pending), selection rerun 11:32 and chain restarted 11:35; simulation's null and checks done (check R fails: rule R pending); training job, scorer, watcher and submission built (dry run 11:49); copy and export checks to rerun once the PC is quieter; correction 3 (11:55: rule R described only; gate P on the PC's stored visit-1 scans, the user's OK to copy 20 people's), its driver waiting for the bank; the user's OK to submit training once every check passes (12:15); simulation done 12:20; copy and export checks pass (12:56, 14:22); chain done with no failure (13:41); the bank step failed on SimpleITK, fixed and resubmitted 13:48; submission check fixed for correction 3. Extra bank built 14:49 (1,565 kept; gate E passes, recorded). **Gate P fails (15:13): 19 of 20 reach its bank (one lost to QC); training not submitted, the user's decision pending.** Correction 4 (about 15:30, the user: "Correct and submit"): QC losses counted; gates recomputed, P passes (15:36). Training submitted 15:40 (`burden-s246-b-s{42,1,2}`, V100); early read set up 16:40 and OK'd (16:42). **Early read scored 18 Dec 06:40: A more, M whole level, M own less, J adds (both); the end-of-training check passes and the early read stands (18 Dec 22:29); step 50,000 described (22:38). Stage done.**
