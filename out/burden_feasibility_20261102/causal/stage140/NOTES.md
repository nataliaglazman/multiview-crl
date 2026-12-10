# Stage 140: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 8197–8314 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 140: does 2 mm training make wmh's own part shared, and do the 2 mm codes read the own parts better? (no training; rules written 7 Dec about 08:30, before its code ran and before any result; the user asked "What if we run the contrastive model at full resolution?", then said "Ok" to writing these rules; submission needs the user's OK after seeing them)

- **Why.**
  - Full resolution (1 mm) would cost about 8× stage 131's 2 mm training and a redesigned encoder, and a fair
    comparison would need a 1 mm autoencoder. This stage first asks whether the step already taken, 3 mm to 2 mm,
    changes the own parts.
  - Stage 139: at 3 mm the two objectives read the table's own parts alike. The one own part like the synthetic
    burden, wmh's, is FLAIR-only (FLAIR image .29, T1 image .01), so a code that agrees across views is not expected
    to keep it.
  - Stage 131: at 2 mm the codes read whole wmh better from both scans (T1 .30–.37 against .24–.25, FLAIR .29–.34
    against .23–.29, every 2 mm seed above every 3 mm seed). If that gain is in wmh's own part, 2 mm makes it shared.
    That is the synthetic setting: a small shared factor whose own part reconstruction missed.
- **The gate.** Step 2, a 2 mm autoencoder (stage 120's trainer on `bank_n4_96`) read the same way, is proposed only if
  W says shared or R says gain. Otherwise neither step 2 nor 1 mm is proposed: going from 3 mm to 2 mm creates no
  own-part content for the objectives to differ on.
- **Representations** (each view's code):
  - 2 mm: stage 131's `adni_n4_96_codebatch_predict1_c20_20k_j3_s{42,1,2}` (labelled `2mm_s{seed}`, as stage 131);
  - 3 mm: `adni_codebatch_predict1_c20_20k_s{42,1,2}`, the same recipe and seeds (stage 90 C's runs), exported by
    stage 131. Both from `adni/stage131/exports/`.
  - The 3 mm image (`bank_n4_64`) and the 2 mm image (`bank_n4_96`): each view's 64 PCA scores on its bank's stored
    basis (`adni_anchors.image_scores`, as stages 105 and 130).
  - Every representation must hold the same subjects in the same order, by its subject ID arrays, or the job stops.
- **Targets, subjects and readout:** stage 139's, unchanged, through its `own_parts.py` (pinned copy, 11daf0021267)
  and the three modules it pins.
  - The table's own parts at k = 0, 1, 3, 5, 10 and 20 on 253 measures. The rules read k = 5.
  - Stage 112's own parts of the five anchors.
  - Stage 105's kernel readout (ridge described): held-out R², with stage 139's 1,000 paired-bootstrap resamples,
    shared by every representation.
- **Readable own parts:** read at kernel R² ≥ .10 by either image (3 mm or 2 mm) in at least one view.
- **Seeds.** A resolution's value is the median over its three seeds. "Apart" means every 2 mm seed is on the same
  side of every 3 mm seed (stage 131's convention). Intervals are the 95% paired-bootstrap interval of the difference
  of the medians.
- **Rule W, wmh's own part read from T1.** t2 and t3 are the median kernel R² of wmh's own part from the T1 code at
  2 mm and at 3 mm; Δ = t2 − t3.
  - **Shared at 2 mm:** t2 ≥ .10, and Δ ≥ +.05 with its interval above 0, and apart.
  - **Not shared at 2 mm:** t2 < .05 and Δ < +.03.
  - Otherwise unresolved.
- **Rule R, the table's own parts at k = 5.** For each code, m is the mean over readable own parts of its R²,
  averaged over the two views. D2 = the median m at 2 mm − the median m at 3 mm.
  - **R can be read only if** at least 20 own parts are readable.
  - **Gain:** D2 ≥ +.03, its interval above 0, and apart.
  - **Loss:** D2 ≤ −.03, its interval below 0, and apart.
  - **Level:** |D2| ≤ .01, its interval within ±.03.
  - Otherwise unresolved.
- **Replicas** (otherwise nothing is read):
  - stage 131's seven anchors (`causal/stage131/out/score.json`, same visit, kernel): all six codes within .005;
  - stage 139's own-part R² for the 3 mm image and `adni_codebatch_predict1_c20_20k_s42` (the same run as stage
    139's pick): every k, measure and view, and the anchors' own parts, within .005;
  - stage 112b's own shares, 5 of 5 within .005, as in stage 139.
- **Described:**
  - wmh's own part from FLAIR, and every anchor's own part per view and seed, for the codes and both images;
  - D2 at every k (kernel; ridge as points), and per family at k = 5;
  - the 2 mm image against the 3 mm image: the own parts each reads, those only one reads, and the mean R²
    difference;
  - each resolution's codes as a share of its own image;
  - the own parts with the largest 2 mm − 3 mm gains and losses.
- **Expectation** (written before any result; confidence low):
  - Replicas exact. 710 training and 272 held-out subjects on 253 measures; 600 and 226 for the anchors.
  - 38–50 readable own parts at k = 5 (stage 139's image read 38). The 2 mm image within ±.01 of the 3 mm image on
    average, as stage 130 found for whole measures.
  - W not shared: t3 −.03 to +.03, t2 under .05. The other anatomy and the covariates explain 36% of wmh's
    variance, and stage 131's 2 mm gain (T1 .24–.25 to .30–.37) fits within that part.
  - R level or unresolved, with |D2| ≤ .02, as stage 131 found for thickness and the hippocampus.
  - So step 2 is probably not proposed.
- **Run:** one CPU-only Run:ai job (`burden-s140`, about 15–30 minutes).
  - It reads stage 131's exports, both banks and stage 139's inputs. Only code is copied to the cluster.
  - Only `score.json` (aggregates) and the logs come back, each checked for subject IDs.
- **Ready 7 Dec about 08:35. Submitted 7 Dec at 08:55 as `burden-s140`**, after the user chose "All of it" (submit stage 140
  and write stages 141 and 142). Every check passed, and the six copies match the PC's. Files in `causal/stage140/`:
  - `resolution_own.py` (d4b32e7b6c30): `score` on the cluster, `rules` on the PC. It imports stage 139's
    `own_parts.py` (11daf0021267) and the three modules that pins, all copied in unchanged.
  - `test_resolution_own.py` (269224ce1315): 7 tests pass on stand-in data.
    - The difference of the medians, "apart" and its interval.
    - Rules W's and R's verdicts on constructed cases.
    - The six exports' paths and both images; a 2 mm bank whose subjects differ stops the job.
    - W calls a 2 mm code holding wmh's own part shared, and codes holding noise not shared.
    - End to end: 2 mm codes holding more own parts gain, and the gate proposes step 2. The same codes at both
      resolutions are level. One cell off in stage 139's replica, and nothing is read. Nothing shaped like a subject ID.
  - `job_s140.sh` (c47341663364), `submit_s140.sh` (437a252ca64b) and `wait_s140.sh` (60a47c74f245), from stage 139's.
  - The replicas cover 156 cells of stage 131 (six codes, two views, 13 targets) and 12,184 of stage 139 (two
    representations, six k, two views, two readouts and 253 measures, plus the anchors' 40).

- **Read 7 Dec about 09:05.** The job ran 08:55–09:00 and was not preempted. `score.json` (66a1d9764092), `rules.txt`
  (555d133ae8c3) and `rules.json` (66eb7ff0df49) are in `causal/stage140/`, with nothing shaped like a subject ID.
  **W unresolved, R unresolved: the gate proposes neither a 2 mm autoencoder nor 1 mm.**
  - **Replicas exact.** Stage 131's seven anchors: 156 within .005, 0 differ. Stage 139: 12,184 within .005, 0
    differ (largest .0000). Stage 112b's own shares: 5 of 5.
  - **The table:** 253 measures on 710 + 272 subjects; the anchors' own parts on 600 + 226. At k = 5, 45 own parts
    are readable: 38 by each image, 7 by one only.
  - **Rule W, wmh's own part from the T1 code:** t2 +.048 (seeds +.080, +.009, +.048), t3 −.002 (−.002, −.013,
    +.006). Δ +.050 [−.009, +.107], apart. Not shared (t2 is under .10), and not "not shared" (Δ is over .03), so
    unresolved: a faint T1-readable part appears at 2 mm.
  - **Rule R, the table's own parts at k = 5:** D2 +.024 [+.011, +.037], every 2 mm seed above every 3 mm seed (m
    .084, .067, .078 against .048, .062, .054). Not a gain (under +.03) and not level, so unresolved: a small,
    consistent gain.
  - **Described:**
    - wmh's own part from the FLAIR code: Δ +.043 [−.004, +.093] (2 mm .124, .063, .086; 3 mm .043, .055, .036).
    - The other anchors' own parts move within noise. The T1 thickness Δ is −.052 [−.106, +.006].
    - The 2 mm image reads the own parts no better than the 3 mm image at any k (−.006 to +.003). The gain is the
      network's: the codes read .53 of their image at 2 mm against .36 at 3 mm. (multiview-crl-62: at 2 mm the tail
      pool's cells are 8 mm against 12 mm, the map 24³ against 16³, and each layer's reach about two-thirds as wide
      in mm.)
    - D2 by k: +.008 (k = 0, whole measures, as stage 131 found), +.022 to +.024 at k = 1–5 (apart), +.022 at k = 10,
      −.009 at k = 20.
    - Per family at k = 5: subcortical volumes +.026 [+.009, +.042] (32), cortical volumes +.028 (6), thickness +.006
      (3), areas +.023 (4).
    - Largest gains: the cerebellar white matter +.07 and +.08, lateral orbitofrontal area, ventral DC, total grey
      matter. Largest losses: the fourth ventricle −.05, the lateral ventricles −.02 to −.03.
  - **Expectation:** replicas, subjects, the readable count (45) and the images' parity right. W's verdict wrong by
    the letter: t2 was under .05 as expected, but Δ reached .050, so unresolved rather than not shared. R right
    (unresolved), with D2 slightly above the ±.02 I expected. Step 2 not proposed, as expected.
  - **Reading.**
    - 2 mm helps the contrastive code a little on the own parts (+.02, consistent over seeds), without the image
      itself carrying more. It does not move wmh's own part into what T1 shows: the T1 code reads .05 of it, against
      the FLAIR image's .27–.29.
    - So 2 mm does not create the synthetic setting (a small factor both scans share). By the rules, neither a 2 mm
      autoencoder nor 1 mm is proposed. The user can still choose one, as with stage 131 after stage 130's gate.

