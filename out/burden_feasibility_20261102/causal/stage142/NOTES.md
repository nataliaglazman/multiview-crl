# Stage 142: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 8443–8542 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 142: does the contrastive code add clinical information to the autoencoder's code, and the reverse? (no training; rules written 7 Dec about 09:00, before its code ran and before any result; the same request as stage 141)

- **Why.** Stages 120 and 124 read the plasma markers and MMSE from each code on its own, and the autoencoder matched
  the chart on every result (CLAIMS A6). Two codes at parity can still hold different parts of a marker. This stage
  asks whether one code predicts what the other code's prediction leaves.
- **The statistic, ΔR²** (target t, base code B, added code X, one view):
  - t̂_B is B's kernel prediction of t: out of fold on the training subjects (5 folds), and from all training subjects
    on the held-out ones. The residual is r = t − t̂_B.
  - X's kernel readout is fitted to r on the training subjects and predicts r̂ on the held-out ones.
  - ΔR²(X | B) = R²(t, t̂_B + r̂) − R²(t, t̂_B) on the held-out subjects: the share of t's variance X adds to B. It is
    near 0 when X holds nothing about t that B lacks.
  - The two views are read separately and averaged.
- **Part A, the synthetic positive control (on the PC):** stage 141's bundles at 10 and 16 units, five fixed folds.
  The targets are the seven true factors; B is the autoencoder and X the contrastive code of the same seed.
  - **Rule Q.** The statistic **sees the known gap** if the contrastive code adds at least .05 to the autoencoder on
    burden (median over seeds) at both widths, with every seed above 0. **Blind** if it adds less than .02 at both.
    Otherwise partly.
- **Part B, ADNI** (one CPU job, submitted only with the user's OK):
  - **Targets**, each on the bank's main same-visit subjects that have it, through stage 117's pinned
    `biomarker_graph.py` loaders:
    - MMSE at the visit nearest the T1, within 180 days;
    - plasma from the draw nearest the T1, within 180 days: log p-tau217, Aβ42/40, log NfL and log GFAP;
    - diagnosis, coded CN 0, MCI 1, AD 2 (the manifest's group column, as stage 106; its three values);
    - age at the T1.
    - Described: APOE4 alleles, sex and years of education. There is no amyloid PET table, so plasma Aβ42/40 and
      p-tau217 stand in for amyloid and tau.
  - **Codes** (each view): the 64³ and 16³ autoencoders and the method's 14-unit chart (`c20_20k_s42_u14`).
    Described: the 20-unit pick (s42) in the chart's place.
  - Fitted on the training split, read on validation and test. Intervals come from 1,000 bootstrap resamples of the
    held-out subjects, drawn once over all of them and shared by every target and code.
- **Rule J, ADNI: does the chart add to the autoencoder?** Read only if Q sees the known gap; read with a caveat if Q
  is partly. Ā_C is the mean over the seven targets of ΔR²(chart | autoencoder), for each autoencoder.
  - **The chart adds** if Ā_C ≥ .02 for both autoencoders, each interval above 0.
  - **It adds nothing** if |Ā_C| ≤ .01 for both, each interval within ±.02.
  - Otherwise partly.
- **Described:** ΔR² per target, view and autoencoder, with intervals; the reverse, ΔR²(autoencoder | chart); each
  code's own R²; the pick in the chart's place; ridge beside the kernel; and on synthetic, every factor and the
  reverse.
- **Expectation** (written before any result; confidence low):
  - Q sees the gap: the contrastive code adds .15–.45 on burden at 10 and 16 units, and little on the other factors.
  - J adds nothing (|Ā_C| ≤ .01). The reverse is also near 0, perhaps slightly positive on age (stage 134: the 64³
    autoencoder reads the brain's size well).
- **Run.** Part A on the PC (`causal/stage142/`), about 10–20 minutes. Part B is one CPU-only Run:ai job
  (`burden-s142`). Only aggregates come back.

- **Code, 7 Dec about 09:15** (in `causal/stage142/`):
  - `added_value.py` (87aa5e98256d): `synthetic` on the PC, `adni` on the cluster, `rules` on the PC. It imports stage
    139's pinned `adni_anchors.py` (da8b2c4ebbc8) and `adni_confounding.py` (d63605f56b51), and stage 117's committed
    `biomarker_graph.py` (b1cf8e46d59c, from 26143e8), all copied in unchanged.
  - `test_added_value.py` (ea36b945e2ae): 5 tests pass on stand-in codes and tables.
    - An added code holding the rest of a target adds, and noise adds nothing; the resampled ΔR² equals the point.
    - Synthetic: an autoencoder missing burden is seen (Q "sees it"), and one holding it is "blind".
    - Stand-in tables are read as stage 117 reads them (same-visit and exclusion rules, the 180-day windows, the logs,
      diagnosis CN/MCI/AD only).
    - ADNI: a chart holding more adds, an equal one adds nothing, and nothing shaped like a subject ID; J is read only
      when Q sees the gap.
  - `job_s142.sh` (e334e9db36c4), `submit_s142.sh` (5eff8405f5a8), `wait_s142.sh` (098bc53fa5d8), from stage 140's.
- **Part B submitted 7 Dec at 09:53 as `burden-s142`**, after the user said "Yes". Every check passed, and the
  five copies match the PC's.
- **Part A read 7 Dec about 09:25** (`synthetic.json` e7ea0051d684, `rules_synthetic.txt` 3850b8c816d2). It ran
  09:22–09:25 on the PC. **Q: sees it.**
  - The contrastive code added to the autoencoder, median ΔR² over seeds (the autoencoder's own R² in brackets):
    - 10 units: burden +.253 (every seed .221–.260; .62), sulcal +.177 (.57), ventricle +.088, thickness +.073,
      temporal +.025, brain +.011, lr +.003;
    - 16 units: burden +.243 (.239–.251; .63), sulcal +.164, ventricle +.072, thickness +.051, temporal +.016,
      brain +.008, lr +.003.
  - The reverse, the autoencoder added to the contrastive code: at most +.010 on every factor at both widths.
  - **Expectation:** burden (.15–.45) right. "Little on the other factors" wrong: sulcal adds .16–.18, the ventricle
    .07–.09 and thickness .05–.07.
  - **Reading.** On the synthetic bank the statistic sees the known gap and more of it: the contrastive code holds
    what the autoencoder misses on four of seven factors, and the autoencoder adds nothing the contrastive code lacks
    about any factor. On ADNI, J is now readable.

- **Part B read 7 Dec about 10:02.** The job ran 09:56–10:00 and was not preempted. `score.json` (4604af7a1248),
  `rules.txt` (8bb42f3f4c93) and `rules.json` (e6773723d869) are in `causal/stage142/`, with nothing shaped like a
  subject ID. **J: partly, by the width of its intervals; the points are near 0 both ways.**
  - Subjects (training + held-out): MMSE 1,008 + 392; plasma 439 + 168; diagnosis 1,016 + 396; age 818 + 311.
  - **Rule J** (Q sees the known gap, so J is read): the mean ΔR² over the seven targets of the chart added to the
    64³ autoencoder is +.008 [−.014, +.029], and to the 16³ −.001 [−.025, +.021]. Both points are within ±.01, but
    the intervals reach past ±.02, so J is partly rather than "adds nothing".
  - **Described:**
    - The reverse, each autoencoder added to the chart: −.007 [−.021, +.008] and −.002 [−.021, +.016].
    - The 20-unit pick in the chart's place: −.006 and −.013.
    - Per target, the chart added to the 64³ (to the 16³):
      - diagnosis +.045 [+.008, +.080] (+.032 [−.006, +.065]);
      - MMSE +.042 [+.003, +.083] (+.023 [−.017, +.062]);
      - age +.011 and +.015; p-tau217 +.015 and +.003; GFAP +.008 and −.008;
      - NfL −.033 and −.013; Aβ42/40 −.033 and −.060 (no code reads it: R² ≤ .02).
    - Each code's own R², the chart against the 64³ and 16³:
      - diagnosis .20 against .13 and .16; MMSE .14 against .10 and .12; p-tau217 .19 against .14 and .15;
      - age .47 against .47 and .44; NfL .20 against .26 and .24; GFAP .15 against .12 and .12.
    - Described targets: sex (the autoencoders .46–.47, the chart .42; the chart adds −.02); education and APOE4 near
      0.
  - **Expectation** (adds nothing, |Ā_C| ≤ .01; the reverse near 0): the points right, the verdict partly (the
    intervals were wider than I allowed).
  - **Reading.** Read jointly, the contrastive content the autoencoder lacks (stage 141) adds nothing on average to
    MMSE, the plasma markers, diagnosis and age. The only hints are diagnosis and MMSE (+.04 against the 64³, with
    intervals above 0). Their own readouts lean the same way (the chart .20 and .14 against .13 and .10). Those two are
    where a follow-up would look first.

