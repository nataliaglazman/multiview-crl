# Stage 198: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 198: on ADNI, do label-free tissue counts per crop read the medial temporal and deep grey anatomy that the crops' intensity components miss? (no training; one CPU job; rules written 13 Dec 08:24, before any of its code and before any result; the user asked "But fundamentally there has to be something else we could do?", I proposed counting tissue instead of projecting regions onto fixed patterns, together with running stage 197 after all, and the user said "Ok")

- **Why.**
  - **Segmenters count.** They agree on the region-specific parts of the hippocampus and amygdala (.46–.74) and of the deep grey nuclei (.41–.61) (stage 191). A segmenter classifies each voxel softly, so a voxel half grey matter counts half, and adds the fractions up. A count follows a structure wherever it sits in a given head, and it accumulates small edge changes over many voxels.
  - **The crops' components project.** Their 64 intensity components project each crop onto patterns fixed across the population and spend their capacity on the largest variation. They read MTL's unique part at .08 and DGM's at .14 (T1, stage 156).
  - **The phantom erases partial volume.** Stages 194 and 195 decide each voxel's tissue at its centre and blur only afterwards, so a sub-voxel edge change survives only as a few flipped voxels. Real scans average tissue over each voxel. Whether a label-free count reads more has to be tested on the real scans.
- **Counts (no labels):**
  - **Images:** each T1 scan of the 2 mm bank (`adni/bank_n4_96`, stored z-scored over the brain, 0 outside), every split.
  - **Tissue model:** a three-class Gaussian mixture of the brain's voxel intensities, fitted per scan with scikit-learn's `GaussianMixture`. Initial means are at the brain's 10th, 50th and 90th percentiles, with seed 0. The classes are ordered by mean: fluid, grey, white.
  - **Soft labels:** each brain voxel's three posterior probabilities. A voxel between grey and white matter is split between them.
  - **Features:** per crop (stage 156's anatomical crops: MT, V, PV, LT, CX, DG, CB), the sum of each class's probabilities inside the crop. That gives three numbers per crop.
  - **Described:** the same in each crop dilated by 2 voxels (4 mm), which holds the structure in more heads.
- **Readout:** stage 156's `read_crop` on each crop's three counts: kernel R², cross-fitted, of each FreeSurfer group's raw measures and unique parts, for stage 156's 1,019 subjects (rebuilt exactly, stage 179's `subjects_156`).
- **Checks (the job stops if any fails):**
  - stage 156's subjects and targets rebuild exactly;
  - stage 156's ANAT step A recomputes from its cached features within .02;
  - every scan's mixture converges;
  - **the counts track anatomy:** VENT's raw measures read at least .50 from V's counts (T1 intensities read .66).
- **Rule R198** (unique parts; the comparison is the T1 intensity components, recomputed in the same job).
  - An own pair **improves** when the counts read its unique part at least .05 above them (stages 179, 190 and 197's line for a gain).
  - **Own pairs:** MT–MTL and DG–DGM, the two groups stage 191 found real.
  - **counting reads more of this anatomy:** both improve;
  - **partly:** one improves (named);
  - **it does not:** neither improves.
- **Described:**
  - every crop's raw and unique reads from the counts, beside the T1 and lower-view intensity reads;
  - the dilated crops;
  - stage 191's agreement between two segmenters as a reference (group medians MTL .32, DGM .51);
  - stage 197's stretch maps, which run beside this job, where its result is back.
- **What follows.**
  - "Reads more" or "partly": a label-free count gets structure-specific anatomy that fixed patterns miss. A per-voxel encoder trained on the T1/FLAIR pair, its outputs summed over regions (the repo's pointwise encoder, so far synthetic only), becomes worth a GPU run. The user decides.
  - "It does not": three brightness classes summed over a population crop do not reach it. The difference from a segmenter is then delimiting the structure itself in each head, which needs a trained per-voxel model.
- **Expectation** (before any result; confidence low): **it does not.** A population crop's grey-matter count mixes the structure with neighbouring cortex and depends on where the structure sits. Segmenters delimit the structure itself.
- **Limits (before any result):**
  - T1 only, three classes, no spatial prior.
  - The deep grey nuclei's brightness lies between grey and white matter, so a three-class model splits them.
  - The crops are population masks on rigidly registered scans.
  - Both segmenters read the same scans.
- **Run and data.**
  - One CPU-only Run:ai job (`burden-s198`, 16 cores, 32–64 GB), with the user's OK ("Ok").
  - Per-subject counts stay on the cluster. Only `score.json`, `rules.txt` and the log come back, each checked for subject IDs.
  - Files go under `causal/stage198/`.
- **Amendment A1, 13 Dec 08:33: the mixture starts from k-means, not fixed percentiles.** Written after the stand-in test and before any ADNI data was touched.
  - **What happened.** On a made-up scan with three known tissues (fluid 3%, grey 33%, white 64%), the mixture started at the 10th, 50th and 90th percentiles put two classes in white matter. The counts came out in the wrong classes (fluid 3,398 voxels against a true 280; white 899 against 5,940).
  - **What changes.** The mixture starts from scikit-learn's default k-means initialisation, with 5 starts and seed 0, keeping the best fit. The classes are still ordered by mean.
  - **Unchanged:** everything else.
- **Built 13 Dec 08:39, before any ADNI data was touched.** Hashes: f0b73d2eca98 score198.py; f127317343d4 test_score198.py; 2d06d60d3a38 job_s198.sh; 482d2f80474c submit_s198.sh; 0a1fdf6b17a2 wait_s198.sh.
  - `test_score198.py` passes (`test_score198.log`), with no ADNI data:
    - **Tissue counts** on a made-up scan with three known tissues match the known voxel counts in each mask, within 3%, and the mixture converges.
    - **End to end** on stage 197's stand-in builder (112 fake subjects): all 112 mixtures converge, stage 156's step A recomputes within .02, and the rules print. The reads at n = 112 mean nothing.
    - **Verdicts:** pass on either side of the .05 gain.
  - The first run failed on the made-up scan, which is what led to A1 (`test_score198_run1.log`).

#### Reading, 13 Dec 10:29 (burden-s198: the copied result was written 10:21 by its fifth pod; every pod ran the same code on the same data; the rules with amendment A1 are unchanged)

- **Run note (written after the result, and after I saw R198's verdict in the job log while looking for the crash; nothing in the rules, code or reading changes).**
  - `score198.py`'s `main()` returns the rules text in its `rules` mode, and `sys.exit()` treats a returned string as an error message: it prints it and exits with status 1.
  - So each pod wrote `score.json` and `rules.txt`, then stopped before the job's own subject-ID check and its DONE line. Run:ai retried it (five pods by 10:24), each overwriting the log. The stand-in test called `main()` directly and the watcher waits for DONE, so neither caught it.
  - I caught the fifth pod's log by polling it every 20 seconds (`logs/stage198_pod5.log`, masked, no subject ID) and copied `score.json` and `rules.txt` back by hand at 10:27 with the watcher's checks: no subject ID, both files unchanged on the cluster during the copy, the JSON parses.
- **Checks passed:**
  - stage 156's subjects rebuilt exactly; its ANAT step A recomputed within .02;
  - every mixture converged (1,019 of 1,019; median class means −1.43, .22 and 1.06 in the bank's z-scored units);
  - **the counts track anatomy:** VENT's raw measures read .51 from V's counts (needs .50; T1 intensities .66), only just.
- **R198: it does not.**
  - MT–MTL: counts −.00 against the T1 intensities' .08, gain −.09.
  - DG–DGM: counts −.00 against .14, gain −.14.
  - The dilated crops read −.01 and −.00.
- **Described:**
  - No crop's counts read any unique part above .10. The highest: GLOBAL from CX .10, VENT from V .06, WMH from LT and CX .05.
  - Raw reads from counts are lower than the intensities' in most crops (for example DG → DGM .04 against .40). They are higher only in the lateral temporal and cortex crops (for example LT → THICK .11 against .02; CX → WMH .27 against .17).
- **Expectation:** "it does not", met.
- **What it means.** Three brightness classes summed over a population box give roughly how much of each tissue the box holds: general atrophy, nothing specific to a structure. Stage 197's stretch maps, which record where tissue moved, do read the specific parts.
- **Results:** `score.json` (8b502b176557), `rules.txt` (19074d7a185e), `logs/stage198_pod5.log` (91b2067d2ed0).
