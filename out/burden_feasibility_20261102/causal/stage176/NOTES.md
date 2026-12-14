# Stage 176: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 176: what does a change in a causal-graph variable look like, decoded from the 2 mm codes? (ADNI only; rules written 10 Dec about 18:15, before its code ran on ADNI and before any result; the user asked "with the adni contrastive model (let's say the 2mm one) can we train a decoder from the codes and then model what a change in a variable from the causal graph might look like decoded?", then chose "ADNI only" over a synthetic check first)

- **Why.** The codes have been read through labels and graphs, never seen as images. A decoder from the frozen code
  turns a shift in the code into a change in the scan. The graphs of stages 115–119 say which shifts mean what:
  - age and sex are parents of the image block (no edges into them, by background knowledge);
  - MMSE is a child of the image (image → MMSE once MMSE is a sink, stage 119); NfL is adjacent in some graphs, and
    where oriented, also a child (stage 119 at 64 units);
  - p-tau217 and Aβ42/40 are never adjacent to the image.
  So for age and sex a decoded shift is an intervention, do(age + 5 years), as far as the code carries it (qualified 11 Dec: an average over people, and only if W blocks every other path; see the end). For MMSE
  and NfL it is the anatomy that goes with a lower MMSE (or higher NfL) at fixed covariates. Under the graph, with no
  hidden confounder, that is the anatomy they depend on. (Withdrawn 11 Dec, triple check: the map regresses the image
  on the variable, so it shows the anatomy that goes with the change, spread over everything correlated with it. It
  is not the features MMSE depends on.) It is not do(MMSE): by the graph, that changes no image.
  p-tau217 gets an association map only.
- **Representations** (2 mm, `adni/bank_n4_96`, matched width 20, each view's own code):
  - **C, contrastive:** stage 131's codes, seeds 42, 1, 2, as exported (`adni/stage131/exports/
    adni_n4_96_codebatch_predict1_c20_20k_j3_s{S}.npz`, gauge recomputed).
  - **A, autoencoder:** stage 157's 2 mm 20-unit autoencoders, seeds 42, 1, 2 (`adni/stage157/ae96_u20_s{S}/
    trained.npz`).
- **Decoders.** For each representation, seed and view, a new decoder from the frozen code to that view's scan.
  - It is the decoder half of stage 157's `train_ae.py` (d78e55d1917a; edge 96, 20 units): one linear map to a 6³
    grid of 64 channels, then four transposed convolutions.
  - Its training is stage 157's: the foreground-weighted squared error, AdamW at 1e-3, batch 32, at most 1,000
    epochs, keeping the epoch with the lowest validation loss and stopping after 50 without a new low, the run's
    seed.
  - The code's units are standardized by the training split's mean and SD.
  - Both representations go through the same procedure, so the arms differ only in the code: 12 decoders.
  - Described: the autoencoder's own decoder (its `models.pt`) through the same maps.
- **Subjects.** Stage 115's main subjects (`biomarker_graph.main_subjects`: kept, T1 and FLAIR at most 30 days apart),
  from every split, since no code saw a label. Each variable uses the subjects that have it and its adjustment set:
  stage 112b's covariates, MMSE and plasma within 180 days of the T1, as in stage 115.
- **Variables.** Each has an adjustment set W and a change Δ:

  | variable | role in the graphs | W | Δ |
  |---|---|---|---|
  | age | parent | sex, APOE4 | +5 years |
  | sex | parent | age, APOE4 | male − female |
  | MMSE | child | age, sex, education, APOE4 | −3 points |
  | log NfL | child where oriented | age, sex, education, APOE4 | +1 SD |
  | log p-tau217 | not adjacent (described) | age, sex, education, APOE4 | +1 SD |

  Education is left out of the parents' sets: it is not constrained in the graphs and may sit downstream of age (birth
  cohort).
- **The decoded map.** For variable X over its subjects:
  - X and each code unit are residualized on W (with an intercept). δ = Δ × the code's slope on X's residual.
  - The decoded map is M_dec = J̄ δ. J̄ is the decoder's Jacobian averaged over every main subject's code, by central
    differences of ±0.25 SD per unit. J̄ uses no label.
  - For the figure, the exact map: the mean over X's subjects of D(z + δ) − D(z).
- **The image's own map.** M_vox = Δ × each voxel's slope on X's residual, the voxel residualized on W, on the scans
  as stored, over brain voxels (non-zero in at least 90% of the training scans).
- **Why not compare the two maps directly.** The noise check (`noise_check.py`, `noise_check.txt`, run before these
  rules) builds a linear stand-in with an exact decoder at n = 860 and 1,400.
  - On pure noise, the correlation of M_dec with M_vox on the same subjects is about .80: both carry the same
    subjects' noise.
  - Across disjoint halves it is about 0 on noise (95% point .27–.36 in the stand-in).
  - Its power: above the null's 95% point in 45% / 71% / 100% of draws at n = 1,400 when X explains 1% / 2% / 5%
    of a code direction; 19% / 31% / 79% at n = 860.
  - An effect outside the code gives cross-half r ≈ 0, while the image's own cross-half agreement is .61.
- **Statistics.**
  - **Cross-half agreement r_x.** 20 random halvings of X's subjects, the same for every representation and seed. In
    each, corr over brain voxels of M_dec from one half with M_vox from the other, both ways, averaged. r_x is the
    median over the halvings.
  - **Null.** 200 permutations of X's residual within each half (the code and the voxels residualized on W in that
    half too), the same permutations for every representation. Each permutation gives a median over the halvings, as
    r_x is. **Above noise** means r_x is above the 95% point of those 200 medians.
  - **Ceiling c_x.** (Corrected 11 Dec, below: not a ceiling. A noise-free map reaches about √c_x; no rule used c_x.) The image's own cross-half agreement: the median corr of M_vox from one half with M_vox from the
    other.
  - **Code partial R².** X's residual predicted from the code's residuals (least squares, 10-fold), with the same
    permutation null. This is the number the noise check ties power to.
- **Gate G, the pipeline sees age.** For an arm, age's r_x is above noise in all 6 cells (3 seeds × 2 views) and every
  decoder's validation loss is finite. An arm that fails G is not read: its decoder or the construction is broken.
- **Rule V, what each arm shows** (sex, MMSE, NfL; per arm): **shown** if r_x is above noise in at least 5 of 6 cells;
  **not shown** if in at most 1 of 6; otherwise unresolved.
- **Rule D, contrastive against autoencoder** (age, sex, MMSE, NfL; both arms past G):
  - **C shows more** if, in both views, every C seed's r_x is above every A seed's (apart), and the median difference
    is at least .05;
  - **A shows more**: the mirror;
  - **level** if the median difference is under .03 in absolute value in both views;
  - otherwise unresolved.
- **Expectation** (confidence moderate for age, low beyond it).
  - G passes in both arms: age moves the ventricles, the hippocampi and the sulci, and r_x sits near c_x.
  - Sex is shown (head size and shape).
  - MMSE is shown in most cells: beyond the covariates the code may explain about 5–10% of it.
  - NfL is unresolved (n ≈ 860, perhaps 2% explained); p-tau217 is at noise.
  - D is level throughout: stage 144 found the 2 mm autoencoder holds about as much as the codes. If anything, C is
    ahead for MMSE in FLAIR, where stage 173 found it keeps WMH volume better.
- **Described.**
  - The figure: for each X, axial, coronal and sagittal slices through the ventricles and hippocampi: M_dec exact
    (C and A, seed 42), M_vox, each also in units of its permutation null's voxel SD, and the group-mean decoded scan
    before and after the shift.
  - Each decoder's validation loss and curve, and the autoencoders' own.
  - How close the linearized map is to the exact one (their correlation).
  - The own decoder's maps against the refit decoder's (arm A).
  - Seed-to-seed agreement of the full-sample maps within an arm.
  - The code partial R² per X and arm, and p-tau217's r_x.
- **Route.** One Run:ai A100 job, `burden-s176`: the 12 decoders, then the maps. (Amended 18:30, below: three jobs, one per seed, any GPU.) Only aggregates leave the cluster:
  - `score.json` (numbers);
  - `training.json` (the decoders' curves);
  - `maps.npz`: 96³ float16 group maps, each an average over at least 400 subjects (as stage 144's maps), checked in
    the job for subject IDs and shape.
- **Files** (`causal/stage176/`): `noise_check.py` and its output `noise_check.txt` (run before the rules), `decode.py`
  (decoders, maps, statistics and the rules), `test_decode.py`, `job.sh` (on the cluster as `stage176/job.sh`),
  `submit.sh` (`DRY=1` checks only) and `wait.sh` (copies the aggregates back into `out/`). `figure.py` is written
  once `maps.npz` is back; it only draws.
- **Built 10 Dec about 18:20, before any ADNI result.**
  - `test_decode.py`, 7 tests:
    - the loss is stage 157's;
    - the slopes equal explicit residualization;
    - the mean Jacobian is exact for a linear decoder;
    - cross-half agreement is near 0 on noise and above its null with signal;
    - the rules;
    - a toy end-to-end run (edge 32, fake tables) with no subject-ID-shaped text in `score.json`.
  - On the 3090, a decoder epoch at 1,121 scans takes about 4 s, and every mean Jacobian about 10 minutes.
  - `DRY=1 submit.sh` passes: the pins (train_ae.py d78e55d1917a, biomarker_graph.py de7ba2556383,
    adni_confounding.py d63605f56b51, adni_anchors.py 29e4d4fc482b), every input, and no output yet.
  - Not submitted: the job needs the user's OK.
- **Route amended 10 Dec about 18:30, before any result** (the user: "does it need to be run on an a100? i think they
  are all busy right now. or just check what is the most efficient submission strategy").
  - **What Run:ai had:** all 24 working A100s were taken (dgxa100-a is down), and 10 of the project's jobs were
    queued for them. The project ran 7 GPUs against a quota of 1, so any new job is over quota and preemptible.
  - The V100 nodes (dgx1-a/b/c, 32 GB) were taking jobs: a job submitted without `--node-type` started on dgx1-a at
    18:20. Earlier, at 17:13, dgx1-a had turned a 16-core request away for want of CPU cores.
  - **This job needs about 5 GB of GPU memory**, measured on the 3090: 1.4 GiB per training batch, plus the
    training split held on the GPU, 2 GB per view.
  - **So three jobs, one per seed** (`burden-s176-s42`, `-s1`, `-s2`; `job.sh SEED`), each training that seed's two
    decoders. Both arms of a seed train on the same GPU (stage 71a: compare arms on one GPU type), and each
    `training.json` records the GPU.
  - Each job runs on any GPU type, requesting 8 cores and 32 GB.
  - The last job to finish with all six decoders trained runs the maps under a lock. `job.sh maps` runs the maps
    alone.
  - Nothing in the rules changes.
- **Submitted 10 Dec 18:30** (the user: "Yes, submit"): `burden-s176-s42`, `-s1` and `-s2`. They started at once,
  on V100-SXM2-32GB nodes. `wait.sh` is watching from the PC (log `causal/stage176/wait.log`); results land in
  `causal/stage176/out/`.
- **Finished 10 Dec 19:18; read 11 Dec about 08:00** (`out/score.json`, `out/maps.npz`, copied back 19:21 after the
  ID check; figures by `figure.py` in `out/figures/`).
  - **Runs.** All 12 decoders trained on V100s and stopped on patience after 82–107 epochs. Validation loss: C
    .308–.311 (T1) and .378–.383 (FLAIR); A .257–.260 and .311–.312. The autoencoder's code decodes the scans
    better, as it was trained to.
  - **G passes in both arms**: age is above noise in 6 of 6 cells, every loss is finite.
  - **V: sex, MMSE and NfL are shown in both arms**, 6 of 6 cells each.
  - **D:**
    - age **unresolved**: A ahead in every cell and the seeds apart in both views, but the median gap is .041 (T1)
      and .024 (FLAIR), under .05;
    - sex **unresolved**: A ahead and apart in both views; the gap is .064 in FLAIR but .049 in T1, just under .05;
    - MMSE **level** (C − A: +.012 / −.022);
    - NfL **unresolved** (−.070 / −.073): apart in FLAIR, not in T1 (C seed 1, .474, is above every A seed).
    - So no variable has C ahead. Where the seeds are apart, A is ahead (age, sex, NfL in FLAIR), but none reaches
      the rule's bar in both views.
  - **r_x by arm** (C range / A range; null 95% points .05–.08 throughout; c_x in brackets):

    | X | T1 | FLAIR |
    |---|---|---|
    | age | .83–.86 / .88 (.85) | .84–.85 / .87–.88 (.85) |
    | sex | .86–.90 / .92–.93 (.93) | .84–.87 / .91–.92 (.91) |
    | MMSE | .43–.56 / .53–.54 (.50) | .45–.50 / .49–.50 (.43) |
    | NfL | .38–.47 / .47 (.28) | .38–.46 / .48–.49 (.34) |
    | p-tau217 | .34–.36 / .35–.36 (.26) | .36–.47 / .42–.45 (.32) |

  - **Against the expectation.**
    - As expected: G passes, sex is shown, MMSE is shown (in all 6 cells; the code's partial R² is .05–.12, inside
      the 5–10% guess).
    - Not as expected: NfL is shown, not unresolved. p-tau217 is not at noise: r_x is .34–.47 in every cell.
    - D is level only for MMSE. For age and sex, A leans ahead. The lean towards C for MMSE in FLAIR did not
      appear (−.022).
  - **Correction to "ceiling c_x".** r_x is above c_x for NfL and p-tau217 in every cell, and for MMSE in most.
    That is not an error:
    - c_x correlates two noisy half-maps. A decoded map lies in the code's 20 directions and sheds most of its noise.
    - A noise-free map would reach about √c_x: age .92 / .92, sex .96 / .95, MMSE .71 / .65, NfL .53 / .58,
      p-tau217 .51 / .56.
    - No rule used c_x, so no verdict changes. The expectation's "r_x sits near c_x" for age held as numbers.
  - **Why NfL and p-tau217 are shown though the code's partial R² is small** (described; plain explanations first):
    - r_x reads the map's shape, not how much of the marker the code holds. The maps of MMSE (lower), NfL and
      p-tau217 (higher) are largely one pattern: larger ventricles and wider sulci, like the age map. (Corrected 11
      Dec: the darker rim of the ventricles holds; wider sulci does not.)
      - The decoded maps of the three correlate .65–.91 with each other in C, and .75–.89 in A. (11 Dec: partly
        shared people and correlated markers, so not independent evidence; see the triple check.)
      - The image's own maps correlate .54–.70.
      - Each is .56–.81 like the age map in C, .59–.74 in A, and .45–.54 in the image.
    - p-tau217 never being adjacent to the image in stages 115–119 means independence given some other nodes, such
      as MMSE or NfL. Here only age, sex, education and APOE4 are held fixed, so its association map need not be
      null. The expectation "at noise" misread the graph.
    - The partial R² is a 10-fold OLS on 20 columns, not stage 105's construction (stage 177's defect). At n = 572
      it gives up about .035 (corrected 11 Dec: about .045) to fitting, which is why NfL and p-tau217 sit at
      .005–.08.
  - **A ahead on r_x while C reads age better.** Age's partial R² is C .42–.48 against A .37–.44 (corrected 11 Dec:
    in T1 only, .42–.48 against .37–.38; level in FLAIR, .43–.47 against .44), but A's r_x is
    higher. A's codes decode the scans more faithfully (lower loss), so its maps carry more of the image's voxel
    detail. The lean in D may be decoder fidelity, not what the code holds about age or sex. The rules don't
    separate the two.
  - **Described.**
    - Linearized against exact maps: .95–1.00.
    - A's own decoder against the refit one: maps correlate .96–.98, and its r_x is within about .02 of the refit's.
    - Seed-to-seed agreement of the full-sample maps: A .93–.98; C .68–.95, with C's MMSE map the least stable
      (.68–.86).
    - Same-sample corr of decoded and image maps: .87–.95 for age and sex, .56–.76 for the markers. This is inflated
      by shared noise (the noise check), so it is described only.
  - **What the maps show** (seed 42; `out/figures/{X}_{view}.png`):
    - Age +5 years: darker and larger ventricles and sulci (withdrawn 11 Dec: the brain's outer edge gets brighter)
      in T1, the same in FLAIR. Both codes' maps look like the image's.
    - Male − female: brighter at the brain's rim and darker in the deep white matter and ventricles. This is mostly
      brain size and shape left after registration. (Corrected 11 Dec: a guess, not tested. Registration was rigid,
      so size is not removed.)
    - MMSE −3, NfL and p-tau217 +1 SD: smaller copies (withdrawn 11 Dec: the scans' own maps are not smaller) of the
      age pattern, centred on the ventricles.
    - The before and after scans differ by a few per cent of the grey range (corrected 11 Dec: not for sex, up to
      about a quarter), so the shift shows in the rows below them, not by eye.
- **Triple check, 11 Dec about 09:10** (the user: "can you triple check the above"). Scripts and outputs are in
  `triple_check/`: `recheck.py` (the rules and every quoted number from `score.json`, without `decode.py`),
  `regions.py` and `rim.py` (the map descriptions, from `maps.npz`) and `simulate.py`.
  - **Confirmed.**
    - The code: the slopes, within-half residualizing, the cross-half correlation in code space, the null, the
      mean Jacobian, the exact map, the partial R² and the rules all do what the rules above say.
      - In the null, the permuted residual is re-residualized on W. Its denominator uses the unpermuted norm, under
        2% off; that scales whole maps, so r_x cannot move.
    - The covariates arrive as age, sex, education, APOE4 (stage 112b's order); NfL and p-tau217 are logged
      (`_plasma_values`); both arms decode the same train and validation subjects (`check_ids`).
    - The bank is stored RAS (`adni_bank.py`, `nib.as_closest_canonical`), so the figures' "subject's left on the
      left" and "front to the right" hold.
    - Nothing per subject came back: no ID-shaped text in `out/`, and `maps.npz` holds 66 group maps only.
    - Rules G, V and D reproduce exactly. Sex's T1 gap is −.0486, so it misses .05 by .0014.
    - Every other range in the reading reproduces.
  - **The √c bound.**
    - r/√c_x is below 1 in all 90 cells (the largest is .96, sex, A seed 42, T1).
    - In a linear stand-in with the effect in the code's 20 directions, r > c whenever voxel noise is spread over all
      voxels, and r never passes √c.
    - The decoded maps' null SD is .23–.36 of the image map's, which is the noise the decoded map sheds.
  - **Corrections** (each also marked where it stands):
    - Age's largest null 95% point is .071, not "≤ .07". Across all cells it is .048–.075.
    - "C reads age better" holds in T1 only (partial R² .42–.48 against .37–.38). In FLAIR it is level (.43–.47
      against .44).
      - For sex in T1 and for NfL in both views, A holds more as well as mapping better (sex T1 .47–.51 against
        .46; NfL .03–.08 against .005–.02).
      - So decoder fidelity is a candidate for A's lead only for age in T1.
    - The cross-validated partial R² loses about .045 to fitting at n = 572, not .035, and about .02 at n = 1,120
      (`simulate.py`). Every partial R² beats its own null (p ≤ .01).
      - With the loss added back, the codes hold roughly 5–7% (C) and 6–12% (A) of NfL's and p-tau217's residual
        variance, and 7–14% of MMSE's. Small, not "near 0".
    - In every map, scans and both codes, both views, the ventricles' 4 mm rim gets darker: 78–99% of rim voxels,
      the strongest change in each map (`rim.py`). Beyond that:
      - Age: the brain's outer 4 mm gets slightly brighter (+.32 of the map's RMS in T1, +.13 in FLAIR). "Wider sulci" is
        withdrawn.
      - Sex: the outer edge is much brighter (+1.35 to +1.62 RMS; 93–96% of edge voxels). Its cause is untested.
      - The scans' own MMSE, NfL and p-tau217 maps are as large as age's (.86–1.08 of its RMS, much of it noise),
        so "smaller copies" is withdrawn. Their decoded shifts are about half (C) to four-fifths (A) of age's.
      - The before-to-after change is 3–6% of the grey range (99th percentile) for age and the markers, and
        22–26% for sex.
    - The child maps regress the image on the variable. They show the anatomy that goes with a lower MMSE (or
      higher NfL), spread over everything correlated with it, not the features MMSE depends on. The rules'
      sentence saying otherwise is withdrawn, and the figure captions are fixed.
    - The maps' likeness to each other is not independent evidence of one pattern:
      - NfL and p-tau217 come from the same 572 people and the markers correlate, so their maps share noise and
        people.
      - Reverse-regression maps of correlated variables resemble each other by construction.
      - What holds without these: all of them darken the ventricles' rim.
  - **Plain explanations not tested here** (each could explain part of the markers' likeness to age and part of
    A's lead):
    - Acquisition is not in W. Stage 125 found the autoencoder's code reads protocol family and phase (.22 / .20
      and .20 / .16), the chart far less.
    - Age enters W linearly. Stage 164 asked exactly whether NfL's link is leftover age or scanner, and its control
      failed, so it is unresolved.
  - **No rule or verdict changes.** G passes, V shows sex, MMSE and NfL in both arms, D is as read. The figures are
    redrawn with the corrected captions.
- **What the maps are, 11 Dec about 12:45** (the user: "but we don't have the image's own map in the counterfactual
  case- where is that image coming from in the first place?").
  - **Neither map is a counterfactual.** No one's scan at a different age, sex or marker level is observed.
    - The image's own map is a difference between people. For each voxel of the stored 2 mm scans, it is the
      slope across the variable's subjects at fixed W, times Δ (`voxel_maps`).
    - The decoded map is the same between-person difference, passed through the 20-unit code and the decoder.
    - Cross-half agreement checks that the code and decoder reproduce the scans' own association. It does not
      check a counterfactual.
  - **For age and sex, "do(age + 5 years)" means an average effect, and only under the graph.** The slope estimates
    E[image | do(age + 5)] − E[image | do(age)] over these people only if W blocks every other path. Scanner
    protocol, ADNI phase, birth cohort and recruitment are all left unadjusted. It is never one person's scan at
    another age.
  - **The figures' "after" scan is not anyone's counterfactual.** It adds the same code shift δ to every subject's
    code. That presumes the variable moves every person by one shift in code space, which nothing here tests.
  - **Where a check against a counterfactual could come from:**
    - Only the synthetic bank has true counterfactual scans: its causal model re-renders a subject with one factor
      changed, as stage 162 did for a second visit. This is the check proposed before the user chose ADNI only.
    - For age on ADNI, the nearest real check is the change within the same people at later visits. Those scans
      are not downloaded yet (the LONI list of 1,690 image IDs; `LONGITUDINAL_PROPOSAL.md`). Even then, disease and
      scanners change along with age.
- **Decoded scans drawn, 11 Dec** (the user: "can you show what the actual decoded images look like instead of the
  heatmaps"). `decoded_images.py` draws from `maps.npz` only:
  - `out/figures/decoded/decoded_{view}.png`: the group-mean decoded scan plus k × each variable's decoded average
    shift, zoomed on the lateral ventricles, for both decoders. k = ±1 is what was decoded; ±2 doubles it linearly.
  - `flicker_{variable}_{view}.gif`: the same images stepping through k.
  - These are group means. Decoding a single person's code needs a cluster run, and anything per subject needs the
    user's OK before it comes to the PC.
