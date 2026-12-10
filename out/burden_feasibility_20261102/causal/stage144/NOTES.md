# Stage 144: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 8675–8830 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 144: at 2 mm, does the autoencoder miss more of the contrastive content, and is it then anatomy? (a 2 mm autoencoder and stages 139–143's comparisons at both resolutions; rules written 7 Dec about 10:24, before its code ran and before any result; the user said "I think we need to run everything at a higher resolution because that's where the fine information is", then "Yes" to these rules, with stage 143 run at 3 mm meanwhile)

- **Why.**
  - At 3 mm, the autoencoders cannot predict 10–14% of the contrastive codes' reproducible content (stage 141), but no
    label shows what it is (stages 138, 139 and 142).
  - The user's reading: the fine information is at a higher resolution.
  - 2 mm is the step that exists: stage 131's codes, three seeds on `bank_n4_96`. Stage 140 found them reading the
    own parts slightly better (+.024), with nothing to compare against. A 2 mm autoencoder makes the comparison like
    for like.
  - 1 mm would need a new bank, a redesigned encoder and about 50–70 A100 hours per seed. It is proposed only if 2 mm
    shows a trend (the gate below).
- **Part A, the FLAIR protocols** (aggregate counts, CPU).
  - Each kept subject's FLAIR protocol family is its series description, as read by stage 125's pinned
    `adni_audit.subjects`.
  - A family is 3D if its name contains "3d", otherwise 2D.
  - Counted overall, by split and by phase, with the T1 families beside them.
  - The contrastive code keeps only what both scans share, so a 2D FLAIR with thick slices caps how fine the shared
    content can be.
- **Part B, the 2 mm autoencoder** (one A100 job).
  - Stage 120's `train.py` (aca825732bfd), copied with one change: the edge is 96, so the bottleneck after the four
    stride-2 convolutions is 6³ instead of 4³.
  - Everything else is unchanged: 14 units, one network per view, the loss, the optimizer, batch 32, seed 42, at most
    1,000 epochs, stopping after 50 without a new low.
  - It is trained on `bank_n4_96` as stored, as stage 120 trained on `bank_n4_64`. Its untrained network is exported
    too.
  - Only the input changes, as stage 131 changed only the bank (multiview-crl-62 reached the same choice). Each
    final cell spans 16 voxels: 32 mm at 2 mm against 48 mm at 3 mm. The linear map takes 13,824 values instead
    of 4,096.
  - The training split sits on the GPU at once: about 4 GB per view at 96³, so it needs an A100.
  - There is no 16³-style autoencoder at 2 mm (it would need its own pooling factor of 6). The comparison is with
    the full-resolution autoencoder only.
  - **Precondition C:** each view stops on patience before the cap. Otherwise part C is not read.
- **Part C, the comparisons at both resolutions** (one CPU job, after B).
  - At each resolution:
    - the three 20-unit seeds (42, 1 and 2): at 3 mm stage 90 C's, at 2 mm stage 131's, both from
      `adni/stage131/exports/`;
    - the autoencoder: the 64³ one at 3 mm (stage 120), the new one at 2 mm;
    - the image's 64 PCA scores from each bank.
  - Every representation must hold the same subjects in the same order, or the job stops.
  - Each statistic is computed at both resolutions on the same held-out subjects with the same 1,000 resamples, so
    each 2 mm − 3 mm difference has a paired interval.
  - **C1, code to code** (stage 141's statistic): G is the median over seeds of the seed's ceiling (its partners cut
    to 14 components) minus P(seed | autoencoder). ΔG = G(2 mm) − G(3 mm).
    - **Rule G2:** **the gap grows** if ΔG ≥ +.03 with its interval above 0; **shrinks** if ΔG ≤ −.03 with its
      interval below 0; **level** if |ΔG| ≤ .01 with its interval within ±.03; otherwise unresolved.
  - **C2, clinical** (stage 142's statistic and targets): the seed-42 code added to the autoencoder. No 2 mm chart
    exists, so the code stands in for it at both resolutions. Ā is the mean ΔR² over the seven targets.
    - **Rule J2, at 2 mm:** **the code adds** if Ā ≥ .02 with its interval above 0; **adds nothing** if |Ā| ≤ .01
      with its interval within ±.02; otherwise partly.
  - **C3, own parts** (stages 139–140's targets at k = 5; readable by either image): D is the mean over readable own
    parts of R²(autoencoder) − the seeds' median R², averaged over the views.
    - **Rule O2, at 2 mm:** **reconstruction falls behind** if D ≤ −.03 with its interval below 0; **better** if D ≥
      +.03 with its interval above 0; **no difference** if |D| ≤ .01 with its interval within ±.03; otherwise partly.
  - **C4, naming** (stage 143's construction with one autoencoder): Y is seed 42, E the autoencoder, and the
    partners seeds 1 and 2, all at 2 mm. The label families, readouts and maps (96³) follow stage 143, with its
    amendment.
    - **Rules D and N at 2 mm,** in stage 143's wording. The 3 mm reference is stage 143's 64³-alone variant.
- **Replicas** (otherwise part C is not read):
  - the 3 mm side reproduces stage 141's P(seed | 64³) for the three seeds, both views, within .005;
  - stage 140's own-part R² for the codes and images at k = 5 within .005;
  - stage 142's ΔR²(s42 | 64³) per target and view within .005.
- **The gate for 1 mm.** 1 mm is proposed only if G2 says the gap grows, O2 that reconstruction falls behind, or J2
  that the code adds. Otherwise it is not proposed: 2 mm then shows no trend for 1 mm to extend.
- **Described:** every number at both resolutions and their differences; G, Ā and D per seed; C4's other directions
  and families; the FLAIR counts beside C1's gap within each FLAIR group (2D and 3D).
- **Expectation** (written before any result; confidence low):
  - A: 2D FLAIR (ADNI's earlier axial protocol) in 30–70% of subjects.
  - B: C holds, with best epochs 30–60 (stage 120: 32–33) and under an hour of training.
  - G2 level or unresolved: the codes gain a little at 2 mm, and the autoencoder gains about as much.
  - J2 adds nothing.
  - O2 no difference or partly (D at 3 mm about +.01; at 2 mm about −.01).
  - C4 names the same family as stage 143 at 3 mm.
  - So 1 mm is probably not proposed.
- **Run.** One Run:ai A100 job (`burden-s144`, 32 cores), parts A, B and C in turn, as stage 120 ran its training
  and comparison in one job. It is submitted only with the user's OK.
  - Only aggregates come back, each checked for subject IDs: `flair.json`, `training.json`, `score.json` and
    `maps.npz` (96³ float16 maps, checked in the job).
- **Ready 7 Dec about 10:30. Submitted 7 Dec at 10:38 as `burden-s144`** (A100, 32 cores), after the user said
  "yes". Every check passed, and the thirteen copies match the PC's. Files in `causal/stage144/`:
  - `train_ae.py` (50802dca847a): stage 120's `train.py` with the 96³ edge (the diff is the edge, the cell count and
    the two linear maps).
  - `high_res.py` (aee10f7206df): parts A and C, and the rules on the PC. It imports ten pinned copies, unchanged:
    stages 139–143's modules and stage 125's two.
  - `test_high_res.py` (9a4a74b40bde): 7 tests pass.
    - Only the two linear maps change shape against stage 120's network, and the 96³ forward pass gives 14 values.
    - A two-epoch training run on stand-in 96³ volumes writes stage 120's exports.
    - G2, J2, O2 and C on constructed cases.
    - C1 sees a gap that grows when the 2 mm autoencoder misses factors the 3 mm one holds.
    - D over the readable own parts.
    - FLAIR counts from stand-in tables (2D/3D by split and phase, no IDs).
    - The rules with their three replicas, and nothing read when C fails.
  - `job_s144.sh` (a2c7f8e43705), `submit_s144.sh` (9964e46aa031; A100, 32 cores), `wait_s144.sh` (fcb7050a6483;
    it waits up to 120 quiet minutes, since training logs only at each view's end).

- **Read 7 Dec about 11:01.** The job ran 10:38–10:59 (training 10:39–10:45, comparisons 10:45–10:59) and was not
  preempted. `score.json` (122f48c2d2cb), `rules.txt` (94fd88017378), `flair.json` (5726a3543646), `training.json`
  (2f5ddc8e86b2) and `maps.npz` (a8e974acd2e4; 8 maps, 96³ float16, checked in the job) are in `causal/stage144/`,
  with figures in `figures/`. **G2: the gap shrinks; O2: no difference; J2: partly; the gate proposes no 1 mm.**
  - **A, the FLAIR protocols.** All 1,552 subjects have a 3D sagittal FLAIR (21 family names, `sagittal_3d_flair` 730
    and `sagittal_3d_flair_msv22` 599 the largest). There is no 2D FLAIR, so slice thickness caps nothing here.
  - **B, precondition C holds.** T1 stopped on patience at best epoch 28 of 78, FLAIR at 31 of 81.
  - **Replicas exact:** stage 141 6 of 6, stage 140 8,096 of 8,096, stage 142 20 of 20 (largest .0000).
  - **C1, G2: the gap shrinks.**
    - G is +.140 [+.126, +.155] at 3 mm and +.069 [+.059, +.078] at 2 mm, so ΔG = −.071 [−.086, −.058].
    - The ceiling falls rather than the autoencoder rising: each 2 mm seed's other seeds, cut to 14 components,
      predict .71–.72 of it, against .76–.82 at 3 mm. The 2 mm autoencoder predicts .64–.67, about the 64³'s .62–.67.
    - C4's share measures the same thing without the cut, as what the other seeds add beyond the autoencoder. It
      is .156 and .164 at 2 mm, against .164 and .159 at 3 mm (stage 143, the 64³ alone): unchanged.
    - So at 2 mm the autoencoder misses no more of the contrastive content than at 3 mm.
  - **C2, J2: partly.** Ā is −.006 [−.031, +.017] at 3 mm and −.002 [−.031, +.023] at 2 mm; the points are near 0,
    the intervals wider than ±.02. Per target at 2 mm, nothing has an interval above 0. NfL is −.097 [−.150, −.044]
    (adding the code hurts it).
  - **C3, O2: no difference.** D is +.004 [−.010, +.021] at 3 mm and −.008 [−.024, +.005] at 2 mm, over 45 readable
    own parts. The difference is −.012 [−.028, −.002].
  - **Post hoc C3 follow-up (not part of O2): region pattern and whole measures.**
    - On 45 readable k=5 own parts, the objective-specific excess at 2 mm is +.08 (below the +.15 prediction
      threshold), and the autoencoder's size correlation is +.27 (below .30): both predictions held. The prediction
      that the 2 mm and 3 mm profiles would differ failed: their Spearman correlation is +.77.
    - On those own parts, 2 mm autoencoder-minus-contrastive-median R² is −.063 for CorpusCallosumAnterior,
      −.082 for CorpusCallosumCentral, and +.013 for CorpusCallosumPosterior. The two middle subdivisions are not
      readable at k=5.
    - Width checks do not suggest width alone explains the regional profile: the 2 mm profile correlates +.60 and
      +.47 with matched-width 3 mm comparisons; width-only 3 mm contrasts correlate −.06, −.04 and +.10. This
      does not fully eliminate the 14-vs-20-unit mismatch at 2 mm.
    - A separate CPU job (`burden-s144-c3`) scored k=0 whole measures on the same 710 training and 272 held-out
      subjects; 192 of 253 measures were readable. It finished 7 Dec 21:14–21:16, wrote `c3_whole.json` and its log,
      and left the original `score.json` untouched. D is −.002 [−.018, +.016] at 3 mm and −.006 [−.017, +.005]
      at 2 mm; the paired difference is −.004 [−.020, +.010].
    - All five whole-measure corpus-callosum differences at 2 mm favor the contrastive seed median (point estimates,
      averaged across views): anterior −.097, central −.107, mid-anterior −.079, mid-posterior −.050, posterior
      −.041. At 3 mm they are −.049, −.072, −.044, −.062 and −.002, respectively. These per-measure values have no
      individual bootstrap intervals; the intervals above apply to the mean over readable measures. The k=0 result
      does not replace O2, which was defined on k=5 own parts. Neither target definition supports a corpus-callosum
      lead for the autoencoder.
  - **C4, D partly; N: views differ.**
    - The top three directions hold .43 in each view.
    - The first direction is weakly named by anatomy in T1 (.21) and unnamed in FLAIR (anatomy .17).
    - Scan statistics add .09 beyond anatomy to T1's first and FLAIR's second direction; acquisition and geometry
      add ≤ .02.
    - Maps: peak |r| .21–.30 against thresholds of .12–.13, with 0.3–3.7% of 189,646 voxels beyond them.
  - **Expectation:**
    - A wrong: I expected 30–70% 2D FLAIR; there is none.
    - B right (best epochs 28–31, six minutes).
    - G2 wrong: I expected level or unresolved; the gap shrinks.
    - J2 near what I expected (points near 0; partly by the intervals).
    - O2 right (no difference; D +.004 and −.008, against my +.01 and −.01).
    - C4 about the same as stage 143 (weakly anatomical at best).
    - No 1 mm, as expected.
  - **Reading.**
    - At 2 mm the autoencoder misses no more of the contrastive content than at 3 mm: less by G, the same by C4's
      share.
    - It does not fall behind on own parts, and neither code adds clinical information to the other. The content it
      misses stays diffuse and at most weakly anatomical.
    - So the step from 3 to 2 mm shows no trend for 1 mm to extend, and the rules propose none. The user can still
      choose it, as with stage 131.

