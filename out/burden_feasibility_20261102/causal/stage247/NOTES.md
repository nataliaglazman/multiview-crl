# Stage 247: rules and readings

Claimed 17 Dec 09:36 by multiview-crl (session 774476b4); 246 went to another session first. Stage 245 split each of
stage 212's 1 mm boxes into a 2 mm part (each 2 mm voxel's eight 1 mm voxels replaced by their mean) and a 1 mm-only
part (the rest). Read alone, T1's 1 mm-only part reads the DGM own part at .061 (R245 "carries") and MTL at .032.
FLAIR's reads about zero. Stage 243 could not see this: a 1 mm box's top 64 components keep only 8% of its 1 mm-only
part.

Still open: is T1's 1 mm-only signal new, or a copy of what the 2 mm part already shows? A bigger putamen shows both
as more grey 2 mm voxels and as edges shifted inside them. Asked "Should I set it up?" about reading the two parts
together, the user said "sure".

### Stage 247: does a box's 1 mm-only part add to its 2 mm part? (no training; one CPU job; written 17 Dec 09:38, before any code or result)

- **Features, per box and scan.** All 256 boxes, `adni/bank_n4_192`, T1 and FLAIR read separately. The parts are
  stage 245's, and every component set is fitted on the bank's training subjects. Three feature sets:
  - **2 mm part:** its top 64 components. This is stage 245's "2 mm part alone", which reads within .002 of the 2 mm
    bank's box.
  - **together:** the 2 mm part's top 64 components and the 1 mm-only part's top 64, side by side (128 features). Each
    part has its own 64 slots, so neither crowds out the other.
  - **width control:** the 2 mm part's top 128 components. It has as many features as "together" but no 1 mm-only
    detail.
- **Readout.** Stage 235's corrected readout, unchanged, on stage 156's 1,019 subjects. The best box is chosen on
  training folds, as in stages 243 and 245. Paired 95% intervals come from 1,000 subject resamples (seed 247). The
  readout puts every feature on unit scale before fitting, so the 1 mm-only components count as much as the 2 mm
  ones.
- **Rule R247** (per scan, MTL and DGM):
  - **"adds"**, when both of these hold:
    - together minus the 2 mm part ≥ .035 with its interval above zero, and
    - together minus the width control ≥ .035 with its interval above zero. This makes sure the gain comes from the
      1 mm-only detail, not from having more features.
  - **"less"**, when together minus the 2 mm part ≤ −.035 with its interval below zero;
  - **"no different"** otherwise.
  - The margin .035 is stage 235's, as in stages 243 and 245. The calls at .02 are described.
- **What follows** (fixed now):
  - Any "adds": the 1 mm-only detail holds deep grey or medial temporal information that the 2 mm image lacks. A
    trained 1 mm box model is worth building; the user decides.
  - None "adds": T1's 1 mm-only signal is a copy of what the 2 mm image shows. 2 mm stays the resolution for the
    boxes, and no 1 mm box model is warranted.
- **Described:**
  - VENT;
  - the original readout;
  - the calls at .02;
  - the boxes chosen;
  - the three anchor boxes (214, 028, 121) read alone with each feature set;
  - the width control against the 2 mm part.
- **Expectation** (written now): "no different" in both scans. The 1 mm-only signal is likely mostly the slope of the
  2 mm image inside each voxel, which neighbouring 2 mm voxels already show. A guess for T1 DGM is together − 2 mm
  part ≈ +.01. The width control should read a little lower than 64 components, as 256 did in stage 243.
- **Gates** (any failure stops the job with no reading):
  - G1: stage 245's anchor reads reproduce within .002, both the "2 mm part alone" and the "1 mm-only part alone"
    (corrected; 3 boxes × 2 scans × 3 groups each).
  - G2: stage 245's report is not stopped and its offsets are the banks'. The banks hold the same subjects in the same
    order. Every 2 mm voxel of the domain has its eight 1 mm voxels in the domain and in one box (stage 245's `cells`).
- **The stand-in test** (before any ADNI run). It runs on stage 243's stand-in worlds with stage 245's stand-in reports
  and must show:
  - G1 reproduces stage 245's stand-in anchor reads exactly;
  - with nothing planted, no call is "adds";
  - with the planted one-voxel checkerboard in one T1 box (its amplitude follows the DGM own parts, and 2 mm means
    cancel it), T1 DGM "adds" and FLAIR DGM does not;
  - nothing that comes back holds an ID-like string;
  - a stopped or moved stage 245 report stops the job.
- **What comes back:** `score.json`, `rules.txt` and the log, each checked for a subject ID.

#### Build (17 Dec 09:52): the stand-in test passes

- **Files:**
  - `score247.py` (stage 245's split; stage 243's helpers; stage 235's readout unchanged);
  - `test_score247.py`;
  - `job_s247.sh`, `submit_s247.sh` and `wait_s247.sh` (stage 245's pattern, written by hand).
- **Stand-in test** (`test_score247.log`, 854 s): stage 243's stand-in worlds with stage 245's stand-in reports.
  - Nothing planted: every gate passes, and stage 245's anchor reads reproduce exactly. Together minus the 2 mm part
    is −.009 to +.002, so no call is "adds".
  - Planted: T1 DGM together minus the 2 mm part is +.894, and minus the width control +.894, so it "adds". FLAIR DGM
    is +.002.
  - A stopped stage 245 report, a moved anchor read and other offsets each stop the job.

#### Submitted (17 Dec 09:53)

- `submit_s247.sh` re-ran every check, copied `score247.py` (4ca904ac3f71) and `job_s247.sh` (aaac0094fb19),
  submitted `burden-s247` (CPU, 32 cores, 64–128G) and started `wait_s247.sh`.

#### Read (17 Dec 10:19): no different in either scan. T1's 1 mm-only deep grey signal is a copy of what the 2 mm image shows

- **Run.** `burden-s247` ran 09:53–10:17 (1,421 s). `run/score.json`, `run/rules.txt` and `run/logs/stage247.log` came
  back after the ID check.
- **Gates pass.**
  - G1: stage 245's 36 anchor reads reproduce exactly (largest difference 0).
  - G2: same subjects, offsets (−1, 0, −1), and every 2 mm voxel's eight 1 mm voxels lie in its box.
- **Reads** (corrected, best box, 1,019 subjects):

  | | T1 VENT | T1 MTL | T1 DGM | FLAIR VENT | FLAIR MTL | FLAIR DGM |
  |---|---|---|---|---|---|---|
  | 2 mm part (64) | .171 | .102 | .140 | .161 | .046 | .060 |
  | together (64 + 64) | .180 | .097 | .125 | .151 | .030 | .061 |
  | width control: 2 mm part (128) | .160 | .089 | .118 | .152 | .039 | .066 |

- **Rule R247** (together minus the 2 mm part; together minus the width control; paired 95% intervals):

  | | together − 2 mm part | together − width control | call (at .02) |
  |---|---|---|---|
  | T1 MTL | −.005 [−.011, +.001] | +.008 [+.000, +.017] | no different (no different) |
  | T1 DGM | −.015 [−.027, −.004] | +.007 [−.014, +.027] | no different (no different) |
  | FLAIR MTL | −.015 [−.021, −.009] | −.009 [−.015, −.001] | no different (no different) |
  | FLAIR DGM | +.001 [−.010, +.011] | −.005 [−.016, +.007] | no different (no different) |

  - The original readout gives the same four calls.
  - Described VENT: T1 +.009 [−.001, +.019] against the 2 mm part and +.020 [+.010, +.031] against the width control.
    FLAIR −.010.
  - The same boxes win with every feature set (214; 028, 121).
- **What follows** (fixed beforehand): no call is "adds". T1's 1 mm-only signal is a copy of what the 2 mm image
  shows, so 2 mm stays the resolution for the boxes and no 1 mm box model is warranted.
- **Plainly.**
  - Read alone, T1's 1 mm-only detail reads DGM at .061 (stage 245). Read beside the 2 mm part, it adds nothing: the
    pair reads .125 against the 2 mm part's .140.
  - Extra features cost this readout something at 1,019 subjects. Adding 64 more 2 mm components lowers T1 DGM from
    .140 to .118. Adding the 1 mm-only part's 64 instead lowers it to .125. The difference, +.007 [−.014, +.027], is
    what the 1 mm-only detail adds, and it is within noise.
  - If the 1 mm-only signal were separate information, the pair should read roughly .14 + .06 less the width cost,
    about .18. It reads .125. So nearly all of the deep grey information in the 1 mm-only detail is information the
    2 mm image already holds. This arithmetic is a rough reading, not a rule.
  - Most likely the detail tracks where edges fall inside the 2 mm voxels, which the neighbouring 2 mm voxels already
    show. That mechanism is a reading, not tested here.
- **Expectation:**
  - "No different in both scans": right.
  - "T1 DGM together − 2 mm part ≈ +.01": wrong in sign (−.015).
  - "The width control reads a little lower": right in T1 (−.012 to −.022). FLAIR's is −.010 to +.005.
- **Limits.**
  - This holds for this readout: 64 components per part and stage 235's kernel readout at 1,019 subjects.
  - The width cost could hide a small 1 mm-only gain. Against the width control, the T1 DGM interval reaches +.027,
    below the .035 margin.
  - A trained 1 mm model could still find detail that no fixed set of components holds. Nothing here points to it for
    the MTL or DGM own parts.
