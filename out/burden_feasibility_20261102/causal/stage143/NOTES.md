# Stage 143: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 8543–8674 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 143: what is the contrastive content the autoencoders lack on ADNI? (no training; rules written 7 Dec about 10:08, before its code ran and before any result; the user said "Sure let's do that" to a stage that reads stage 141's contrastive-only content against every label and scan-quality measure and maps where in the image it lives, and asked at which resolution stages 141 and 142 ran: 3 mm)

- **Why.**
  - Stage 141: the 64³ and 16³ autoencoders cannot predict 10–14% of the 20-unit codes' reproducible content (G
    +.140 and +.103).
  - No FreeSurfer measure, plasma marker or age shows it (stages 138, 139 and 142). The only hints are diagnosis and
    MMSE (+.04, stage 142).
  - Two readings remain: anatomy no label measures, or nuisance that a session's two scans share (the head's position
    in the box, registration, session-level contrast). A code trained to agree across views keeps either.
  - One clue: the 16³ autoencoder sees 12 mm cells, yet it leaves less (.10) than the 64³ (.14). So the content may be
    coarse rather than fine.
- **The content, built without labels.** Per view, on all 1,552 subjects, with stage 141's five fixed folds:
  - Y is seed 42's 20-unit code (the method's pick; stage 131's 3 mm export).
  - E is the two autoencoders' codes side by side (28 units). Y′ is seeds 1 and 2 side by side (40 units).
  - For each fold, stage 142's `base_and_added` (pinned): Y's residual on E, out of fold within the other folds; Y′'s
    kernel readout fitted to it; the fold's prediction R̂.
  - R̂ is the part of seed 42's code that the autoencoders cannot predict and the other seeds can: the
    contrastive-only content. Its principal directions are fitted on all subjects, with each subject's scores on the
    top three.
- **Label families**, each on the subjects that have it:
  - **anatomy:** stage 138's 253 FreeSurfer measures, icv-adjusted (stage 139's `own_parts.table`), and log icv;
  - **clinical:** age, sex, education, APOE4 alleles, diagnosis (CN, MCI, AD) and MMSE (stage 142's loaders);
  - **acquisition:** site, the T1 and FLAIR protocol families, the ADNI4 protocol, phase and field strength, one-hot
    (stage 125's pinned `adni_audit.py`);
  - **scan statistics:** each view's noise, spread and skewness (stage 125's pinned `nuisance.py`);
  - **geometry:** each view's brain-mask volume and centroid in the bank's box.
  - Described: plasma (p-tau217, Aβ42/40, NfL, GFAP) on its 607 subjects.
- **Readout.** A family's R² for a direction's score: ridge (penalty by leave-one-out on the fitting folds), pooled
  over five folds of the family's subjects.
- **Rule D: is the content concentrated?** D is the share of R̂'s variance in its top three directions, averaged
  over the views.
  - **Concentrated** if D ≥ .60.
  - **Diffuse** if D < .40.
  - Otherwise partly.
- **Rule N: what is the first direction?** Per view, for R̂'s first direction:
  - **named by a family** if that family reads it at R² ≥ .30, at least .10 above every other family;
  - **shared** if two or more families read it at ≥ .30, within .10 of the best;
  - **unnamed** if no family reaches .20;
  - otherwise weakly named (the best between .20 and .30).
  - N's verdict is the views' if they agree, otherwise "views differ". A name in acquisition, scan statistics or
    geometry reads as nuisance; one in anatomy or clinical reads as content.
  - **Amended 7 Dec about 10:09, before any code ran,** on multiview-crl-62's caveat. Scan statistics carry anatomy
    on these scans: stage 125's trained codes read them at .13–.80, the untrained twins at .10–.27. A brain mask's
    volume carries the brain's size. So for scan statistics and geometry, N uses each family's gain over anatomy,
    R²(anatomy and the family together) − R²(anatomy), on the subjects with both. Acquisition, clinical and anatomy
    use their own R². icv moved from geometry to anatomy.
- **Where in the image** (described): per view, the correlation over subjects between each of the top three scores
  and each voxel of the bank's scans, inside the population brain mask.
  - The threshold is the 95th percentile of the largest |r| over 20 permutations of the scores.
  - The maps (`maps.npz`, aggregates over 1,552 subjects, nothing per subject) come back to the PC and are shown as
    slices through the largest |r|.
- **Replica:** stage 141's held-out P(seed 42 | 64³) and P(seed 42 | 16³), kernel, both views, within .005 (fitted
  on the training split, read on validation and test). Otherwise nothing is read.
- **Described:**
  - the share of seed 42's variance that R̂ holds, beside stage 141's G;
  - directions 2 and 3 by N's wording;
  - every family's R² per direction and view, and all families together;
  - the plasma family;
  - the 64³ autoencoder alone as E.
- **Expectation** (written before any result; confidence low):
  - The replica is exact, and R̂ holds .08–.14 of seed 42's variance.
  - D is partly or concentrated: the first direction carries most of the content.
  - N names the first direction by geometry or acquisition (nuisance the two scans share), not by anatomy. The 16³
    autoencoder leaving less suggests coarse content, such as the head's position in the box. Its map would then be
    a smooth gradient across the box, not a structure.
- **Run.** One CPU-only Run:ai job (`burden-s143`), about 30 minutes, submitted only with the user's OK.
  - It reads the exports, both autoencoders, the bank's images and the tables on the cluster.
  - `score.json` and `maps.npz` (aggregates) come back, each checked for subject IDs.
- **Ready 7 Dec about 10:13. Submitted 7 Dec at 10:23 as `burden-s143`**, after the user said "Yes" to submitting it
  at 3 mm while the 2 mm step is written. Every check passed, and the eleven copies match the PC's. Files in
  `causal/stage143/`:
  - `name_content.py` (fcbf9d40fcc7): `score` on the cluster, `rules` and the figures on the PC.
  - Its nine pinned modules, copied in unchanged:
    - from stage 139: `adni_anchors.py` da8b2c4ebbc8, `shared_measures.py` bc51d9a6b49d, `adni_confounding.py`
      d63605f56b51, `own_parts.py` 11daf0021267;
    - from stage 141: `code_to_code.py` 161ddf192cb7;
    - from stage 142: `added_value.py` 87aa5e98256d, and stage 117's `biomarker_graph.py` b1cf8e46d59c;
    - from stage 125: `adni_audit.py` c9dd99300fd3 and `nuisance.py` a40e0127a372 (unchanged since 4 Dec, per
      multiview-crl-62).
  - `test_name_content.py` (c18307cd17a6): 5 tests pass on stand-in data.
    - The content is what the seeds share and the autoencoders lack: the first direction is the contrastive-only
      factor (R² > .7), not the shared ones (< .2).
    - A family's R²; a scan-statistics family that repeats anatomy gains nothing over it; a geometry family with
      its own driver does.
    - N, D and the reading on constructed numbers.
    - The bank's rows are matched by ID in any order; stage 125's statistics run; the maps peak where the score
      lives, above the shuffles' threshold.
    - The replica, and nothing read when it fails.
  - `job_s143.sh` (4796925a9838): `maps.npz` is checked in the job (64³ float16 maps; no key shaped like an ID)
    before it may leave.
  - `submit_s143.sh` (38f4ca615fcb) and `wait_s143.sh` (3263abbad65e), from stage 142's.

- **Read 7 Dec about 10:29.** The job ran 10:23–10:27 and was not preempted. `score.json` (7914ee0252bc), `rules.txt`
  (b9e2b156142e) and `maps.npz` (331b141c6a1c; 8 maps, 64³ float16, checked in the job) are in `causal/stage143/`,
  with figures in `figures/`. **D partly; N unnamed: the content is diffuse, and no label family names it.**
  - **Replica exact:** 4 of 4 within .005.
  - Subjects per family: anatomy 982, clinical 1,120, acquisition, scan statistics and geometry 1,552, plasma 607;
    788 with every family.
  - **The content.**
    - With both autoencoders as E, P(seed 42 | E) is .737 (T1) and .758 (FLAIR); the other seeds add .062 and .057.
    - With the 64³ alone, P is .633 and .652, and the seeds add .164 and .159.
    - So the two autoencoders together hold more than either; the 16³ holds part of what the 64³ misses.
  - **Rule D:** the top three directions hold .39 (T1) and .42 (FLAIR), mean .405: partly, just above diffuse. The
    first direction alone holds .17–.18.
  - **Rule N:** the first direction is unnamed in both views.
    - Anatomy reads it best, at .18 (T1) and .14 (FLAIR), under the .20 that "weakly named" needs.
    - Clinical +.01; acquisition +.01 and +.03; scan statistics beyond anatomy +.02 and +.01; geometry beyond anatomy
      .00.
    - All families together .14 and .13.
  - **Described.**
    - Second directions: T1 unnamed (anatomy .18, acquisition .08); FLAIR weakly named by anatomy (.23).
    - Third directions: unnamed (anatomy .06 and .17).
    - Plasma reads none (≤ .00). With the 64³ alone as E, the first direction is unnamed in both views.
  - **Maps.** Peak |r| .19–.24 against shuffle thresholds of .11–.12, with 1.0–2.4% of the 55,766 brain voxels
    beyond them.
    - The T1 first direction is a band of negative correlation along the deep white matter above the corpus
      callosum and around the ventricles, with faint positive cortex and cerebellum.
    - The FLAIR second direction is positive along the midline and ventral brain.
    - These are coherent structures, not a gradient across the box.
  - **Expectation:** replica right. The share was wrong: .057–.062 with both autoencoders (I expected .08–.14) and
    .16 with the 64³ alone. D right (partly). **N wrong:** I expected geometry or acquisition (shared nuisance).
    Geometry adds .00 beyond anatomy, and acquisition at most .08.
  - **Reading.**
    - The contrastive-only content is not head position, scanner, protocol or scan statistics. It is spread over many
      directions.
    - FreeSurfer's regional measures read it only weakly (.14–.23), and the maps put it in tissue (deep white
      matter, midline structures).
    - That is consistent with anatomy that volumes and thickness do not summarize, such as tissue intensity or
      contrast in white matter. It is a reading of the maps, not a test.
    - It also fits the user's view that fine anatomical detail is what the autoencoder misses. Stage 144 asks
      whether 2 mm makes the gap larger.

