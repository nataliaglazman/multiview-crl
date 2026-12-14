### Stage 182: does ICA split ADNI's 2 mm contrastive codes into components that reproduce across seeds? (no training; rules written 11 Dec about 11:45, after the null and power simulation on synthetic codes and before any ADNI result; submitted 11:50, read 11:53; the user chose "ICA stability check" when asked which ADNI check to draft first)

- **Why.**
  - Two views identify the shared anatomy only as a block. Any invertible remix of a code holds it as well, so a
    code's units mean nothing on their own, and two training seeds are two remixes of one content.
  - Labels name directions (stages 105–143) but leave the contrastive-only content unnamed (stage 141, A3e).
    Footprints (stage 54) gave identity only to factors with a place of their own.
  - ICA picks one remix, by non-Gaussianity. On the bank's Gaussian factors it did no better than PCA (item 33), and an
    independence penalty gave independent units that were not the factors (stage 104). Real anatomy is skewed in
    places (white-matter lesions, ventricles), so ADNI is where ICA could work. It has not been run on ADNI's codes.
  - If the content has independent non-Gaussian parts, each seed's ICA finds them and the seeds' components agree one
    to one. If not, ICA's pick is arbitrary, and the seeds agree no better than random rotations of the same codes.
- **Codes.** 2 mm, 20 units, seeds 42, 1 and 2, both views, as stages 175 and 181 read them:
  - contrastive: `adni/stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s{seed}.npz`;
  - autoencoder (comparator): `adni/stage157/ae96_u20_s{seed}/trained.npz`;
  - described: the 1 mm contrastive pair, seeds 1 and 2 (`adni/stage157/exports/…_j6_s{1,2}.npz`). Seed 42's 1 mm
    export stays unread, so stage 157's confirmation stays blind.
  - Subjects: the bank's 1,552 (1,121 training, 275 validation, 156 test).
- **Statistic** (`ica_stability.py score`; per group of codes, view and pair of seeds, so three pairs per view).
  - **Design "halves" (the rule's).** The 1,552 subjects are split once into two random halves (seed 182, 776 each).
    One seed's FastICA is fitted on one half and the other seed's on the other half, then the roles are swapped.
    The components are scored on all 1,552 subjects. Two fits on disjoint subjects cannot pick a direction from the
    same subjects' quirks, and one unusual scan cannot make a component.
  - FastICA: logcosh, unit-variance whitening, as many components as the code's effective rank (20 unless units are
    redundant), at most 500 iterations. A code's Gaussian part never converges; on a simulated pair, 2,000 iterations
    gave the same components.
  - The two seeds' components are matched one to one (Hungarian) on |Spearman ρ|. Spearman, so a component read
    through a monotone bend in one seed still matches.
  - **Null:** 200 random rotations of each code's whitened units, matched the same way. Any two codes that hold the
    same content match at some level. The threshold is the 95th percentile of the largest matched |ρ| over the
    rotations.
  - **Count** for a pair: matched components above the threshold, the smaller of the two assignments. Also kept: the
    mean matched |ρ| against the rotations' (the gap), and the top three matched |ρ|.
  - **Comparators:** PCA (its components matched and counted the same way), the autoencoder's codes, and each seed
    against itself (ICA on its own two halves).
- **Rule R (contrastive 2 mm codes): how many components every pair of seeds reproduces, in both views.**
  - **Splits:** every one of the three pairs reproduces at least one component, in both views. The number reported is
    the smallest count over the six pair-views.
  - **Partly:** in each view, at least one pair reproduces a component, but not every pair does.
  - **No split:** a view where no pair reproduces any component.
- **Gate P: what a miss can mean** (it does not change R; "splits" stands at any agreement, since the null is clean).
  The mean cross-seed linear R² of the contrastive pairs (least squares on the training subjects, read on the held-out
  ones, both views):
  - **at least .80:** a miss is evidence against strongly non-Gaussian parts (heavy tails or two modes);
  - **.70 to .80:** a miss is weak evidence;
  - **below .70:** the test cannot see, and a miss means nothing.
  - The gate is calibrated at the bank's n only (`rules` refuses to read it more than 10% away). Nothing was simulated
    between R² .53 and .75, so the .70 boundary is a judgement, not a measurement.
- **Described, not ruled:**
  - the autoencoder's codes under the same statistic, and the contrastive count against the autoencoder's;
  - the 1 mm contrastive pair (seeds 1 and 2);
  - design "same" (both seeds fitted on the training subjects, read on the held-out ones), whose null is inflated
    (below);
  - each seed against itself (ICA on its own two halves);
  - each code's component shapes (excess kurtosis and skewness on held-out subjects);
  - PCA's count, as the reminder that reproducible is not the same as a factor: PCA reproduces whenever the
    variances are unequal.
- **Plain explanations to check before reading a reproduced component as an anatomical part** (after the read, with
  labels; not part of this job):
  - a curve: a non-linear function of content the code already holds is skewed, so ICA can find and reproduce it (none
    reproduced in the simulation at weight .3, but real codes' curves are not the simulation's);
  - groups: sex (head size), diagnosis or acquisition (field strength, protocol, site) make two or more modes;
  - a cluster of unusual scans present in both halves.
- **Afterwards (a second step, only if components reproduce, with the user's OK):** name each reproduced component
  against FreeSurfer's table, the UC Davis WMH, age, sex, diagnosis and acquisition, and map it with stage 143's
  voxel correlations (`causal/stage143/name_content.py`, `correlation_maps`), described only.

#### The null and power simulation (11 Dec, on the PC, synthetic codes only; `sim.json`)

- **Set-up** (`ica_stability.py simulate`; the same functions as `score`).
  - 1,552 subjects, split as the bank is. Seventeen latent sources (about the width ADNI's codes level off at,
    stage 127).
  - Three seeds per run, each its own well-conditioned random map of the sources to 20 units: each source onto its own
    orthonormal direction, scaled by 0.6–1.4.
  - Optional curves: six squares and products of the sources, at weight .3 of the linear part (item 33's harmonics).
  - Reading noise .3 or .6 per unit. This sets the cross-seed linear R² (about .84 / .75 with curves at .3; about
    .5 at .6).
  - Sources:
    - null: all Gaussian;
    - weak: three mildly skewed (gamma(8): skewness .71, excess kurtosis .75);
    - strong: five planted (two gamma(2): skewness 1.4; Laplace; two-mode; gamma(8)), the rest Gaussian.
  - Eight runs per cell, three pairs per run, 100 rotations per comparison.
  - A first try with unconditioned Gaussian maps made some sources nearly unreadable; it was dropped.
- **Results** ("splits": share of runs where every pair reproduced ≥ 1 component, R in one view; count per pair;
  per pair, planted sources recovered / reproduced but neither; ICA's mean matched |ρ| minus the rotations'):

  | design | sources | noise, curves | cross R² | splits | count | recovered / neither | gap |
  |---|---|---|---|---|---|---|---|
  | halves | null | .3, 0 | .84 | 0 of 8 | .00 | – / .12 | −.002 |
  | halves | null | .3, .3 | .75 | 0 of 8 | .00 | – / .12 | +.003 |
  | halves | null | .6, 0 | .53 | 0 of 8 | .04 | – / .04 | +.000 |
  | halves | null | .6, .3 | .46 | 0 of 8 | .00 | – / .17 | −.002 |
  | same | null | .3, 0 | .84 | **2 of 8** | .58 | – / .58 | **+.018** |
  | same | null | .3, .3 | .75 | **1 of 8** | .62 | – / .62 | **+.024** |
  | halves | weak | .3, 0 | .83 | 0 of 8 | .00 | .00 of 3 / .12 | −.001 |
  | halves | weak | .3, .3 | .74 | 0 of 8 | .04 | .04 of 3 / .08 | −.000 |
  | halves | weak | .6, 0 / .6, .3 | .53 / .47 | 0 of 8 | .00 | .00 of 3 | −.005 |
  | halves | strong | .3, 0 | .84 | **8 of 8** | 2.12 | 2.04 of 5 / .17 | +.054 |
  | halves | strong | .3, .3 | .75 | **6 of 8** | 1.25 | 1.08 of 5 / .12 | +.041 |
  | halves | strong | .6, 0 | .53 | 0 of 8 | .42 | .25 of 5 / .21 | +.009 |
  | halves | strong | .6, .3 | .47 | 0 of 8 | .12 | .12 of 5 / .12 | +.003 |

  ("neither" counts a single assignment's passes before the smaller of the two is taken, so it is not the count's
  false-positive rate; that rate is the null rows' count.)
- **Reading.**
  - The halves design's null is clean: no run gave "splits" (0 of 32 over the null cells), and ICA matched no better
    than the rotations.
  - Fitting both seeds on the same subjects is not: a Gaussian content gave "splits" in 3 of 16 runs, with ICA
    above the rotations by .018–.024. That is why "same" is described only.
  - Power depends on how well the seeds agree. With strong parts present, "splits" in 8 of 8 runs at R² .84, 6 of 8
    at .75 with curves, and 0 of 16 at about .5. About 2 of the 5 planted parts were found per pair; in the
    single-pair checks they were the Laplace and two-mode sources.
  - Mildly skewed parts are invisible at this n (0 of 32).
  - No curve reproduced at weight .3.
- **Expectation** (written before any ADNI result; low confidence).
  - The 2 mm contrastive codes' cross-seed R² is .70–.80 (the 2 mm seeds agree less than the 3 mm ones, stage 144).
  - R: partly. A component or two reproduce in some pairs: two modes from sex (head size) or acquisition, or the
    ventricles' skew.
  - The autoencoder reproduces as many or more, from acquisition. At 3 mm it read the T1 protocol family .22 / .20
    above label shuffles, against the chart's .03 / .03 (stage 125).
  - The 1 mm pair is like the 2 mm pairs.
- **Run.** One Run:ai CPU job (`burden-s182`, 4–8 cores, no training, minutes). It reads the exports where they are;
  only `score.json` and the logs (aggregates over subjects) come back, each checked for anything shaped like a subject
  ID. No per-subject component scores are written. **Submitted 11 Dec 11:50 with the user's OK** ("Submit it"); `wait_s182.sh` watches it. Just before, the wait script got stage 150's guard: it also stops when Run:ai says the job ended or is gone.
- **Built 11 Dec, about 11:45.** Files in `causal/stage182/`:
  - `ica_stability.py` (676655d7466d): `simulate`, `score` (cluster), `rules` (PC, with gate P), `merge`;
  - `test_ica_stability.py` (dc6fa3a99f9f): 9 tests pass on the PC. They cover the Spearman match, one-to-one
    matching, planted sources recovered across two mixes in both designs, a Gaussian null under "halves", the
    sources/curves/neither sorting, the rotation null, the effective rank, the halves and the cross-seed R²;
  - `job_s182.sh` (b92b22cd0c7d), `submit_s182.sh` (bb05cdee68d0), `wait_s182.sh` (aeae036d3b3a), as stage 143's.
    The submit script checks the tests, every input on the cluster (never seed 42's 1 mm export), that nothing of stage
    182 exists there yet, and the runai login; `DRY=1` runs only the checks;
  - `sim.json` (83afd6c36b09) and `sim/` (the three simulation parts and their logs).
  - Smoke run on stand-in exports (synthetic codes in the real format, IDs `sub0000`…, 440 subjects, three groups
    including the two-seed 1 mm pair): `score` and `rules` run end to end, and no output holds anything shaped like a
    subject ID. At 440 subjects the gate correctly refuses to read.

#### Results (read 11 Dec 11:53; `rules.txt`, `score.json`, `logs/`)

- **The run.** Submitted 11:50; the job ran 11:50:15–11:52:49 on one CPU node. The watcher first stopped a minute in:
  its new guard took Run:ai's momentary "workload not found" right after the submission for a deleted job, and the
  rules were read on a half-written `score.json` (the contrastive codes' T1 view only; kept as `rules_partial.txt` and
  `wait_early.log`). The guard now needs three such answers in a row. The full read replaced the partial one; nothing
  in the rules changed.
- **Rule R: no split.** No component is reproduced by every pair of seeds in both views.
  - T1: no pair. In each pair one of the two assignments reproduced one component and the other none (top matched
    |ρ| .67 / .61 / .59 against thresholds .61 / .60 / .59).
  - FLAIR: seeds 42–1 and 42–2 one each (|ρ| .70 and .63 against .60); seeds 1–2 none (.57). The stored aggregates
    hold matched values, not component indices, so whether both are the same seed-42 component cannot be read.
- **Gate P: a miss is weak evidence.** Mean cross-seed R² .74 (pairs .73–.76). At about this agreement the simulation
  found strong parts in one view in 6 of 8 runs; in both views at once would be rarer.
- **Expectation:** R² .70–.80 right (.74). "Partly" wrong: no split (FLAIR alone would have read partly). The
  autoencoder "as many or more": 0 against 0. The 1 mm pair alike, but unreadable (below).
- **Described:**
  - Autoencoder (2 mm): no split either (T1: one component in seeds 42–1 and 42–2, none in 1–2; FLAIR none), though
    its seeds agree far better (R² .93), so by the gate a miss is evidence against strongly non-Gaussian parts in its
    code. Its most heavy-tailed components are the most extreme (excess kurtosis up to +21.0, against at most +12.5 in
    the contrastive codes): directions carried by a few unusual scans, which the halves design does not let count.
  - 1 mm pair (seeds 1, 2): count 0 in both views at R² .67, where the test cannot see.
  - **A post-hoc lead, not a rule reading:** ICA's mean matched |ρ| over the rotations' (the gap). Contrastive T1
    −.001 / +.025 / +.023, FLAIR +.018 / +.029 / +.028 (per view +.016 / +.025). In the simulated null at R² .75–.84
    the per-pair gap's 95th percentile was +.016, and no run's three-pair mean passed +.011 (16 runs); with strong
    parts the per-pair mean was +.048. So the seeds' ICA picks agree a little more than chance and far less than with
    strong parts: weak non-Gaussian structure spread over many directions, too weak for any one component to pass.
    Groups (sex, diagnosis, scanner) would give this as readily as anatomy. The autoencoder's gaps (T1 +.009 / +.034 /
    −.012, FLAIR +.013 / +.018 / +.034) sit at an agreement the null was not simulated at.
  - Within one seed (its own two halves), 0–3 components reproduce (contrastive T1 2 / 1 / 2, FLAIR 0 / 1 / 2): each
    seed has a few stable non-Gaussian directions that the other seeds do not share at the threshold.
  - Design "same": contrastive 0–1 per pair, autoencoder 2–8. Its null is inflated (3 of 16 runs split at R²
    .75–.84) and was not simulated at the autoencoder's .93, so it is not read.
  - PCA reproduces 2–3 components per contrastive pair and 2–4 per autoencoder pair: the seeds share a variance
    profile, which is not a split into factors.
- **Reading.** Label-free ICA does not split ADNI's contrastive content into parts that every seed reproduces. At the
  seeds' agreement this is weak evidence against strongly non-Gaussian parts (heavy tails, two modes), and says
  nothing about mildly skewed ones. Under the rule there is nothing for the naming step to name. Relating the code to
  the image stays with labelled directions (stages 105–143, mapped with stage 143's voxel correlations).
