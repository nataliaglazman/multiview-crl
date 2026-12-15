### Stage 207: does the 1 mm contrastive code hold content the 2 mm code does not? (no training; rules written 14 Dec about 11:15, before this stage's code exists, before its simulation and before any of its results; the user asked "i am also struggling to believe that running the model at 1mm instead of 2mm really adds nothing to our representation! how can this be", then said "sure" to a check of whether the 1 mm code holds anything the 2 mm code does not, multiview-crl-e0)

- **Why.**
  - Every 1 mm reading so far went through FreeSurfer's table, which is built from regional volumes and averages.
    Averaging 2×2×2 blocks of voxels largely keeps those.
    - Stage 157 step 1: the 1 mm image reads the table no better than the 2 mm image (every target within ±.013;
      stage 130 found the same going from 3 mm to 2 mm).
    - Stage 157 (three seeds): the 1 mm codes read thickness and the hippocampus within .04 of the 2 mm codes (T1
      unresolved); FLAIR wmh is +.096 (apart); the ventricles are −.04 (apart, below).
    - Stage 190: regions' voxel components read the same anatomy within .01.
  - Nothing so far asks whether the 1 mm code itself differs from the 2 mm code, whatever the table says.
  - **Known before these rules:**
    - stage 157 (all steps, three seeds);
    - stage 188's 1 mm pair (cross-seed share .70–.74 with one partner; memorised more than 2 mm);
    - stages 181 and 192 (the 1 mm both-scan gap);
    - the 2 mm cross-seed shares (stage 188: .86–.88 with two partners).
    - No 1 mm code has been predicted from a 2 mm code, or the reverse.
- **Codes** (exports on the cluster; nothing is retrained).
  - **2 mm:** stage 131's seeds 42, 1 and 2 (`adni/stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s{seed}.npz`).
  - **1 mm:** stage 157's seeds 42, 1 and 2 (`adni/stage157/exports/adni_n4_192_codebatch_predict1_c20_20k_j6_s{seed}.npz`;
    sha256 c7ad31f66026, 20271d2dbd85 and 6b5c8d7e350d, as stage 192 recorded).
  - **What differs between the two:**
    - The recipe is the same: 20 units, 20,000 steps, T1 and FLAIR views.
    - Each resolution has its own bank.
    - `--jitter` is 6 at 1 mm and 3 at 2 mm, which is the same 6 mm.
    - The same network sees a field twice as fine. At 1 mm, TailCode's map is 48³ with 4 mm cells, against 24³ with
      8 mm cells at 2 mm, and every layer's reach in mm is halved.
  - **Subjects:** 1,121 training subjects and 431 new ones (275 validation, 156 test). **Gate I:** all six exports
    hold the same subjects in the same order, or the job stops.
- **Statistic** (`resolution207.py`), for each target code: resolution r, seed s, view v.
  - Each unit is standardized on the training subjects (stage 188).
  - **Partners:**
    - same-resolution partners are the other two seeds at r (same view, concatenated);
    - other-resolution partners are the same two seed numbers at the other resolution.
    - Both sides therefore use the same seed numbers and differ only in resolution. The target's own seed number at
      the other resolution is not used, because one seed may share its start or batch order across banks.
  - **Prediction:** stage 188's shared part (`memorisation.shared_part`): RBF kernel ridge on the same 3 × 3 grid and
    the same 5 folds (split seed 188).
    - Training subjects are predicted out of fold.
    - New subjects are predicted from a fit on all training subjects.
  - **W:** the share of the target's variance among new subjects that its same-resolution partners predict (stage
    188's cross-seed share). **X:** the same from its other-resolution partners.
  - **Added share g:**
    - take the target minus X's prediction (out of fold for training subjects);
    - predict that remainder from the same-resolution partners, the same way;
    - g is the share of the target's variance among new subjects that this second prediction explains: (Σ‖E‖² −
      Σ‖E − Q‖²) / Σ‖Z‖², each centred on the new subjects.
    - In words: what a code's own resolution's other seeds predict of it beyond what the other resolution's codes
      predict.
  - **Per resolution:** A_r is the median over the three target seeds of g averaged over the two views.
    - **A1** is content only the 1 mm seeds share; **A2** is content only the 2 mm seeds share.
  - **Intervals:** 1,000 resamples of the new subjects (seed 207), with the predictions held fixed and the same
    resamples for every target, so A1 and A2 are paired.
  - New subjects only: content a seed memorised for its training subjects does not agree across seeds for new
    subjects, so it cannot raise g.
- **The null and the margin** (simulation on the PC, synthetic codes, before any ADNI result; `resolution207.py simulate`).
  - **Null:** six seeds hold one content, each through its own map, curves and own part (stage 188's generator). Three
    are labelled 1 mm and three 2 mm. The generator's noise is set so that W (two partners, new subjects) is about .86,
    stage 188's 2 mm value; the set value and the W reached are reported.
  - **g\*** is the 95th percentile over null runs of the larger of A1 and A2 (family-wise over the two), from at least
    60 runs.
  - **Power:** the three 1 mm seeds share extra content that the 2 mm seeds lack, sized to .02, .05 and .10 of a 1 mm
    code's variance (at least 20 runs each). For each size the simulation reports how often rule R reads "1 mm adds",
    and the smallest size detected in at least 80% of runs.
  - If g\* is above .05, the rule still reads, and the reading says what it cannot see.
- **Gates.**
  - **I:** the six exports hold one set of subjects in one order (above).
  - **R:** each 2 mm target's W equals stage 188's cross-seed share for that seed and view, within .005 (stage 188's
    `score.json`: .857/.867, .873/.880, .856/.858 for seeds 42, 1 and 2, T1/FLAIR).
  - If I or R fails, nothing is read.
- **Rule R** (with g\* from the simulation):
  - **1 mm adds:** A1 ≥ g\* with its interval above 0, and A2 < g\*.
  - **1 mm loses:** A2 ≥ g\* with its interval above 0, and A1 < g\*.
  - **They differ:** A1 and A2 both ≥ g\*, each with its interval above 0.
  - **Same content:** A1 and A2 both < g\*.
  - Anything else is unresolved.
- **What each verdict would mean:**
  - **1 mm adds:** the 1 mm code holds what the 2 mm code holds and more. If that extra part reads anatomy, the table
    under-reports what 1 mm adds.
  - **Same content:** within seed noise, 1 mm adds nothing to the representation, not just nothing the table sees.
  - **They differ:** the two codes hold partly different content. Whether resolution or the network's change drives it
    stays open (below).
  - **1 mm loses:** the 2 mm code holds content the 1 mm code misses, for example through the 2 mm network's larger
    reach in mm.
- **Described, not ruled:**
  - W and X for every seed and view at both resolutions. 1 mm's three-seed W is new.
  - **Naming the added content** (the second prediction Q, per target; training subjects out of fold). Two label
    families are read, as stage 143's rule N reads them:
    - **anatomy:** FreeSurfer's table with log icv;
    - **acquisition:** site, T1 and FLAIR protocol, ADNI4 protocol, phase and field strength.
    - Each is read as the pooled ridge R² of Q's columns, cross-fitted over the subjects with labels. The whole target
      code is read the same way for reference. Medians are taken over seeds and views per resolution, with Q's size
      (g) beside them.
  - The time per resolution.
- **Plain explanations, named before the results:**
  - **Seed noise:** three seeds per resolution; g\* comes from the null.
  - **A different network, not a finer image:** at 1 mm the network's cells and reach in mm are halved and its shift is
    6 voxels rather than 3. Content found only at 1 mm may come from that change, not from the finer image.
    - This stage cannot separate the two. A 1 mm network trained on 2 mm scans upsampled to 1 mm would, at about 50–70
      A100 hours per seed; it is not proposed.
  - **Shared input, not anatomy:** the 1 mm seeds see the same 1 mm images. What averaging removes (fine noise
    texture, scanner sharpness) could be shared by them without being anatomy. The naming's acquisition family looks
    for it.
  - **The kernel misses part of what the codes share:** the second prediction then recovers some of what X missed,
    even with one content on both sides. The null includes this, because its codes are nonlinear in the content.
  - **Memorisation:** stage 188 found the 1 mm pair memorised more. g is read on new subjects only, where memorised
    content does not agree across seeds. It can only lower g.
- **Expectation (before results), low confidence:** they differ, with A1 and A2 each about .05, and the 1 mm-only part
  reading little anatomy.
- **Built (14 Dec 11:25, multiview-crl-e0).**
  - `resolution207.py` (73cd5f69121a): the statistic, the simulation, the score and the rules. `memorisation.py` is
    stage 188's copy (ae0cecd5ed06), unchanged; every prediction goes through its `shared_part`. The naming's label
    modules are stage 187's pinned copies.
  - `test_resolution207.py` (14 tests pass):
    - the added share and its resamples;
    - every verdict;
    - the generator's added content holds its set share exactly;
    - at small n a planted 1 mm-only content reads A1 > .12 with A2 < .05, and the null reads both below .05;
    - gate I refuses swapped subjects; the score writes no subject ID;
    - the naming builds anatomy (with log icv) and acquisition on stand-ins;
    - the rules stop on gate R, or when the simulation is too small.
  - Job scripts: `job_s207.sh`, `submit_s207.sh` (`DRY=1` makes only the checks), `wait_s207.sh` (stage 188's, adapted).
    Not dry-run: the checks read the cluster, and submission waits for the user's OK.
  - **Calibration (11:16–11:22, PC, synthetic, before any ADNI result).** Spread 0.6 gives the null's W .862 (1 mm
    side) and .857 (2 mm side), against stage 188's real .857–.880; spreads 0.45/0.35/0.25 give .91/.94/.97. The
    simulation runs at 0.6 (80 null runs; 20 power runs at each of .02, .05 and .10), started 11:23.
  - **Amendment A1 (11:25, after the calibration, before the simulation's g\* and any ADNI result).**
    - The calibration's null A values all lie within ±.002, so g\* will sit near zero. Rule R then reads any
      consistent difference between the resolutions as real, however small.
    - The simulated null is cleaner than real seeds: its six seeds hold exactly one content. Real 1 mm and 2 mm
      networks also differ in reach and shift (the "different network" explanation). "They differ" is therefore the
      likely verdict, and its sizes carry the meaning.
    - Added, described only: D = A1 − A2 with its paired interval (the same resamples). Above zero means the 1 mm code
      holds more that the 2 mm code lacks than the reverse. Rule R is unchanged.
- **Simulation (11:23–12:06, PC, synthetic, before any ADNI result; `sim.json`).**
  - Null: 80 runs; W .856 (1 mm side) and .858 (2 mm side). The larger of A1 and A2 is about 0 at the median and .0073
    at its largest. **g\* = .0049.**
  - Under the rule as first written, the null reads "same content" in 76 of 80 runs (2 "adds", 2 "loses"). Power for
    "1 mm adds" is .95 at .02, .75 at .05 and .45 at .10: it falls as the effect grows.
  - **Why:** planted 1 mm-only content raises A2 too (median A2 .0016, .0035 and .0051 at the three sizes; A2/A1
    median .14, .09 and .06; 95th percentile .43, .17 and .09). The 1 mm partners carry the extra content, which the
    2 mm target lacks. That makes the kernel's reading of the 2 mm code through them less complete, and the 2 mm
    seeds recover the rest. So a large real 1 mm-only content would read "they differ" under the rule as first
    written.
- **Amendment A2 (12:07, after the simulation, before any ADNI result).**
  - Rule R compares each side with g\* plus 0.20 times the other side, not with g\* alone:
    - 1 mm adds: A1 ≥ g\* + .2·A2 (interval above 0), and A2 < g\* + .2·A1;
    - 1 mm loses: the mirror;
    - they differ: both exceed their thresholds, intervals above 0;
    - same content: neither does.
  - 0.20 covers the 95th percentile of A2/A1 at .05 and .10 (.17, .09) and the median at .02 (.14). At .02 the
    absolute A2 stays under g\* anyway.
  - On the same runs the amended rule reads "same content" in 77 of 80 null runs (1 "adds", 2 "loses"). Power is
    1.00 at each of .02, .05 and .10.
  - The rule as first written is printed beside it. `resolution207.py` 87d843d4e886 (`LEAK = 0.20`);
    `test_resolution207.py` c7fdddf02126 (15 tests pass).
  - The leak is measured on simulated codes; the real kernel's leak may differ. D = A1 − A2 (amendment A1, described)
    does not depend on it.
- **Submitted (14 Dec 12:09, multiview-crl-e0).** The user said "yes" to the dry run and submission.
  - The first dry run passed, but it compared only seed 42's 1 mm export with stage 192's checksum: `ssh` inside the
    `while read` loop consumed the file's other lines. Fixed (`< /dev/null`, plus a three-line check).
  - The second dry run matched all three 1 mm exports (c7ad31f66026, 20271d2dbd85, 6b5c8d7e350d) and the stage187
    label modules.
  - `submit_s207.sh` copied `resolution207.py` (87d843d4e886), `memorisation.py` (ae0cecd5ed06) and `job_s207.sh`
    (checksums checked), then submitted `burden-s207` (CPU).
  - `wait_s207.sh` (PID in `wait.pid`) copies back the aggregates and reads the rules.
- **Read (14 Dec 12:13, multiview-crl-e0; `rules.txt`, `rules.json`, `score.json`).** The job ran 12:09–12:11 (measure
  77 s, naming 14 s). The inputs' checksums are in `inputs.txt`; the 1 mm ones are stage 192's.
  - **Gates:** I passes (six exports, 1,121 training and 431 new subjects in one order); R passes (2 mm W equals stage
    188's cross-seed share, largest difference .0000).
  - **A1 (1 mm-only content) +.091 [+.084, +.097]; A2 (2 mm-only content) +.017 [+.015, +.019].**
  - **Rule R (amendment A2): 1 MM ADDS.** A2 is under its threshold (g\* + .2·A1 = .023). As first written: they
    differ.
  - **Described:**
    - D = A1 − A2: +.074 [+.067, +.081].
    - Each 1 mm target's g (T1/FLAIR): seed 42 .086/.096, seed 1 .067/.076, seed 2 .105/.097. Each 2 mm target's:
      .015–.019.
    - W (own resolution's other seeds): 1 mm .814, 2 mm .865 (stage 188's). The 1 mm seeds agree with each other
      less, as stage 188's pair showed.
    - X (the other resolution's codes): 1 mm targets read from 2 mm codes .712; 2 mm targets read from 1 mm codes
      .806. The 1 mm codes hold most of what the 2 mm seeds share (.806 of the .865 reachable). The 2 mm codes hold
      less of what the 1 mm seeds share (.712 of .814).
    - **Naming** (pooled ridge R², cross-fitted; anatomy on 982 subjects with the full table, acquisition on 1,552):
      - The 1 mm added part reads anatomy .159 (targets .14–.19) and acquisition .092 (.08–.11). The whole 1 mm code
        reads anatomy .253 and acquisition .038.
      - The 2 mm added part reads anatomy .116 and acquisition .008. The whole 2 mm code reads anatomy .229 and
        acquisition .018.
      - In shares of the 1 mm code's variance: about .015 is table anatomy the 2 mm codes lack (.091 × .159); about
        .008 is acquisition. Most of the added part is named by neither family.
  - **Against the simulation:**
    - A2 is .017, against the leak the simulation shows for a 1 mm-only content of this size (A2 median .005, largest
      .008 at .10). So part of A2, about .01, is probably 2 mm-only content of its own, not leak.
    - The amended rule's .2 allows A2 up to .023 here. The reading "1 mm adds" rests on that allowance; with a leak
      factor at the simulation's .10 value (.09), A2 would exceed it and the rule would read "they differ".
    - **The robust statement is D:** the 1 mm code holds about .07 more of its own than the 2 mm code holds of its
      own.
  - **Expectation against result:** I expected "they differ" with each side about .05, and the 1 mm-only part reading
    little anatomy. A1 is about twice that and A2 a third. The 1 mm-only part reads anatomy at about 60% of the whole
    code's rate, and acquisition at about 2.4 times.
  - **Plain explanations:**
    - Seed noise is ruled out: every 1 mm target's g exceeds g\* (.0049) by 14 to 21 times, and the intervals are
      narrow.
    - **A different network, not a finer image:** not separable here. The 1 mm network's cells and reach in mm are
      half as large, so it may encode more local structure from the same information.
    - **Shared input, not anatomy:** in part. The added part reads acquisition at .092 against .038 for the whole
      code. So scanner-specific fine texture is in it, but it is not most of it.
  - **What it means:**
    - The 1 mm code does hold something the 2 mm code does not: about 9% of its variance, on which the three 1 mm
      seeds agree for new subjects.
    - Earlier readings found "no gain" because they went through FreeSurfer's table. Only about a sixth of this part
      is linear in that table (about 1.5% of the code), too little to move a table readout. Stage 157's small 1 mm
      gains (hippocampus +.04, FLAIR wmh +.10) are consistent with it.
    - What the rest is, finer anatomy the table lacks or nonlinear structure, needs a finer yardstick (hippocampal
      subfields, lacunes) or a decoder.
    - The 2 mm code is mostly contained in the 1 mm code (A2 .017).
