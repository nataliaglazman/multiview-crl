# Stage 245: rules and readings

Claimed 17 Dec 08:13 by multiview-crl (session 774476b4); 244 went to another session a minute earlier. Stage 243 found
that stage 212's boxes show no more of the medial temporal (MTL) and deep grey (DGM) own parts at 1 mm than at 2 mm, in
T1 or FLAIR. The user: "can you show me the 1mm vs 2mm images. this result doesnt make sense to me". On public brains
(`figures/res_1mm_vs_2mm/`, no ADNI scan), 1 mm is visibly sharper. The detail only 1 mm has is 11–14% of each anchor
box's voxel-to-voxel variation in Colin27 (one person) and 4–6% in the MNI152 average, mostly at tissue edges. Offered:
- the average ADNI images at both sizes, brought back;
- one person's panel, kept on the cluster;
- per box, how much of the person-to-person variation is 1 mm-only detail, and how much of it the readout's top 64
  components carry.

The user said "yeah let's do that".

### Stage 245: what do ADNI's 1 mm boxes hold that the 2 mm boxes do not? (no training; one CPU job; written 17 Dec 08:15, before any code or result)

- **The split.**
  - Each 1 mm box is stage 243's: one of stage 212's GEO256 boxes, on the 1 mm bank's grid with offsets (−1, 0, −1).
  - Per person, each box is split into two parts that add up to the image:
    - **the 2 mm part:** each 2 mm voxel's eight 1 mm voxels replaced by their mean. This is the 2 mm image made from
      the 1 mm one.
    - **the 1 mm-only part:** the image minus its 2 mm part. It sums to zero inside every 2 mm voxel.
  - The two parts are at right angles inside every 2 mm voxel. So their person-to-person variances add up exactly to
    the image's.
- **Data.**
  - The scans are `adni/bank_n4_192` (1 mm), with T1 and FLAIR read separately.
  - Pictures and shares use the bank's training subjects. These are the subjects the readout's 64 components are fitted
    on.
  - Reads use stage 156's 1,019 subjects, as stage 243 did.
- **A. Average pictures** (aggregates; they come back):
  - Over the training subjects, the mean image at 1 mm and its 2 mm part.
  - The person-to-person SD of the image, of its 2 mm part and of its 1 mm-only part.
  - Coronal slices through the centres of the three anchor boxes (214 for MTL; 028 and 121 for DGM), with the box
    masks.
  - Drawn on the PC as `figures/res_1mm_vs_2mm/adni_average.png`.
- **B. One person** (stays on the cluster):
  - The first test subject in bank order: T1 and FLAIR at 1 mm, the 2 mm part and the 1 mm-only part, on the same
    slices.
  - Saved as one PNG with a text key in `adni/stage245/one_person/`.
  - It is never copied to the PC. No subject ID is written in it or beside it.
- **C. Shares per box and scan** (all 256 boxes; training subjects):
  - **f:** the 1 mm-only part's share of the box's person-to-person variance.
  - **What the readout keeps:** the share of the 2 mm part's variance, and of the 1 mm-only part's, that lies in the
    1 mm box's top 64 components. These components were the features in stage 243. Beside it, the share of the 2 mm
    part's variance in its own top 64 components, which were stage 243's 2 mm features.
  - **How concentrated the 1 mm-only part is:** the share of its variance in its own top 64 components. Beside it, the
    same share for white noise's 1 mm-only part with the same subjects and box size (one seeded draw per box).
- **D. The 1 mm-only part read on its own** (1,019 subjects; stage 235's corrected readout):
  - Features are each box's top 64 components of its 1 mm-only part, fitted on training subjects.
  - Per scan and group (VENT, MTL, DGM): the best box chosen on training folds, as in stage 243, and the three anchor
    boxes alone.
  - The anchor boxes' 2 mm parts are also read alone, beside stage 243's 2 mm anchor reads. They differ only where a
    2 mm voxel reaches past the brain mask.
- **E. Sharpness by direction** (training subjects; described):
  - Per person and scan, the mean squared difference between neighbouring 1 mm voxels along each axis (left–right,
    back–front, down–up), inside the domain.
  - Reported as each axis's share of the three, with quantiles and a histogram over people.
  - A scan made from thick slices and resampled to 1 mm is smooth across its slices. For example, an axial FLAIR with
    5 mm slices would have a small down–up share.
- **Reading, fixed now.**
  - **R245** (per scan, MTL and DGM): the 1 mm-only part "carries size information" if its best-box read (D) is
    ≥ .035, stage 243's margin. Otherwise the call is "no".
  - **What follows:**
    - Any "carries": a trained 1 mm readout could find what stage 243's 64 components missed. That is worth proposing;
      the user decides.
    - All "no": this readout finds nothing in the 1 mm-only detail about these structures' sizes, and that explains
      stage 243.
  - A, B, C and E are described.
- **Expectation** (written now, to be checked):
  - f is larger than in Colin27, perhaps 20–50%. One scan's noise falls mostly in the 1 mm-only part (7/8 of white
    noise does).
  - The 1 mm box's top 64 components carry most of the 2 mm part's variance that the 2 mm box's own 64 carry, but only
    a small share of the 1 mm-only part's.
  - The 1 mm-only part's own top 64 components carry little more than white noise's do.
  - The 1 mm-only part reads VENT a little, from the ventricle edges, and reads MTL and DGM below .035 in both scans.
  - FLAIR's down–up share is lower than T1's if ADNI's FLAIRs were acquired as thick axial slices.
- **Gates** (any failure stops the job with no reading):
  - G1: the full 1 mm anchor reads reproduce stage 243's within .002 (corrected readout, 64 components; 3 boxes ×
    2 scans × 3 groups).
  - G2:
    - stage 243's report is not stopped, and its offsets are the banks';
    - the two banks hold the same subjects in the same order;
    - every 2 mm voxel of the domain has its eight 1 mm voxels in the domain and in one box.
  - G3: in every box, the 2 mm part's and the 1 mm-only part's variances add up to the image's, within 1e-6 (relative).
- **The stand-in test** (before any ADNI run). It runs on stage 243's stand-in worlds (1,019 subjects, built with
  `adni_bank.py`'s functions) and must show:
  - G1 reproduces the stand-in stage 243 report;
  - with nothing planted, no 1 mm-only read reaches .035;
  - with stage 243's one-voxel checkerboard planted in one T1 box (its amplitude follows the DGM own parts, and 2 mm
    means cancel it), the 1 mm-only read of T1 DGM reaches .035 in that box and FLAIR's does not;
  - the split adds up;
  - nothing that comes back holds an ID-like string;
  - the one-person PNG is written only under `one_person/`;
  - a stopped or moved stage 243 report stops the job.
- **What comes back:** `score.json`, `rules.txt`, `avg245.npz` and the log, each checked for a subject ID.
  `avg245.npz` holds slices of means and SDs over about 1,100 people.

#### Build (17 Dec 08:31): the stand-in test passes

- **Files:**
  - `score245.py` reuses stage 243's grid helpers and stage 235's readout unchanged;
  - `test_score245.py`;
  - `job_s245.sh`, `submit_s245.sh` and `wait_s245.sh` (stage 243's pattern);
  - `figures/res_1mm_vs_2mm/adni_average.py` draws `avg245.npz` on the PC.
- **The one-person panel** is written as a PNG by the scorer's own writer (zlib), because the cluster image's
  requirements do not list matplotlib.
- **Stand-in test** (`test_score245.log`, 625 s): stage 243's stand-in worlds, 1,019 subjects.
  - Helpers pass.
  - Nothing planted: every gate passes and the anchor reads of stage 243's stand-in report are reproduced exactly. The
    1 mm-only best-box reads are −.003 to +.001, so every call is "no".
  - Planted (a one-voxel checkerboard following the DGM own parts in one T1 box): the 1 mm-only read of T1 DGM is +.884
    ("carries"). FLAIR DGM is −.002 ("no").
  - A stopped stage 243 report, a moved anchor read and other offsets each stop the job.
  - Only score.json, rules.txt, avg245.npz and one_person/ are written, and no stand-in ID appears in what comes back.
- **Stand-in shares (for orientation only).** In the null world the anchor box's 1 mm-only part is 14% of its variance,
  but its own top 64 components hold 97% of it, against 21% for white noise. Most of it is the stand-ins' smooth
  patterns, which leave a low-rank residual inside each 2 mm voxel, so these shares say nothing about ADNI.

#### Submitted (17 Dec 08:59)

- Submitted after the user logged in to Run:ai ("logged in"). `submit_s245.sh` re-ran every check, copied
  `score245.py` (b7ac5a8522b4) and `job_s245.sh` (e99baf112c4e), submitted `burden-s245` and started
  `wait_s245.sh`.

#### Read (17 Dec 09:27): T1's 1 mm-only detail carries deep grey size information (R245 T1 DGM "carries"); stage 243's 64 components kept almost none of it

- **Run.** `burden-s245` ran 08:59–09:20 (1,259 s). `run/score.json`, `run/rules.txt`, `run/avg245.npz` (36 slices
  of means and SDs over 1,121 people) and `run/logs/stage245.log` came back after the ID check. The one-person panel
  is on the cluster in `adni/stage245/one_person/`.
- **Gates pass.**
  - G1: all 18 anchor reads of stage 243 reproduce exactly (largest difference 0).
  - G2: same subjects, offsets (−1, 0, −1), and every one of the 290,818 2 mm voxels has its eight 1 mm voxels in its
    box.
  - G3: the split adds up (largest relative error 3.7e-15).
- **C. Shares** (1,121 training subjects; all 256 boxes, median [5%, 95%]):

  | | T1 | FLAIR |
  |---|---|---|
  | f, the 1 mm-only share of the person-to-person variance | .208 [.111, .330] | .224 [.154, .290] |
  | the 1 mm box's top 64 keep, of the 2 mm part | .771 [.707, .863] | .731 [.610, .835] |
  | the 1 mm box's top 64 keep, of the 1 mm-only part | .079 [.041, .130] | .080 [.047, .140] |
  | the 2 mm part's own top 64 keep | .855 [.778, .927] | .824 [.679, .908] |
  | the 1 mm-only part's own top 64 keep | .408 [.307, .543] | .411 [.310, .516] |
  | white noise's 1 mm-only part, own top 64 | .100 | .100 |

  For the anchor boxes, f is .214 / .157 / .138 for T1 (214, 028, 121) and .218 / .176 / .169 for FLAIR. Their top 64
  keep .066–.085 of the 1 mm-only part.
- **D. Reads** (1,019 subjects, corrected readout):

  | | T1 VENT | T1 MTL | T1 DGM | FLAIR VENT | FLAIR MTL | FLAIR DGM |
  |---|---|---|---|---|---|---|
  | 1 mm-only part alone, best box | .131 | .032 | **.061** | .096 | −.008 | .019 |
  | anchor box, 1 mm (stage 243) | | .093 (214) | .149 (028) | | .044 (214) | .068 (028) |
  | anchor box, 2 mm part alone | | .102 | .152 | | .046 | .071 |
  | anchor box, 2 mm (stage 243) | | .100 | .152 | | .044 | .071 |
  | anchor box, 1 mm-only part alone | | .032 | .067 | | .003 | .019 |

  - The best boxes for the 1 mm-only part are T1: VENT 131, MTL 214, DGM 028 and 121. FLAIR: VENT 035 and 131, DGM
    028; MTL's pick varies by fold.
  - Box 121's 1 mm-only part reads T1 DGM .068.
  - The 2 mm part made from the 1 mm image reads within .002 of the 2 mm bank's box, as it should.
- **E. Sharpness by direction** (share of neighbour differences, median): T1 .337 / .315 / .348 and FLAIR .339 / .308 /
  .353 (left–right / back–front / down–up). No direction is smoother in either scan. So in this bank the FLAIRs are
  as fine down–up as across, not resampled thick slices.
- **CALLS (R245):**
  - T1: MTL no (.032), DGM **carries** (.061).
  - FLAIR: MTL no (−.008), DGM no (.019).
  - **What follows** (fixed beforehand): a trained 1 mm readout is worth proposing; the user decides.
- **Plainly.**
  - Stage 243 read each 1 mm box through its top 64 components. Those components are almost all 2 mm patterns: they
    keep 77% of the box's 2 mm part and 8% of its 1 mm-only part. That is why the 1 mm box read like the 2 mm box
    (.149 against .152 for T1 DGM at box 028).
  - The 1 mm-only detail is about a fifth of how people differ within a box. It is not just noise: its own top 64
    components hold 41% of it, four times white noise's 10%.
  - In T1 it carries deep grey size information on its own (.061 to .068, against .152 for the 2 mm part) and a
    little medial temporal (.032 against .102). In FLAIR it carries almost none, which is FLAIR's contrast again.
- **Open: new information, or a copy?** A bigger putamen shows in the 2 mm part (more grey voxels) and in the 1 mm-only
  part (its edge sits at another place inside the 2 mm voxels). Much of the 1 mm-only detail may be the slope of the
  2 mm image inside each voxel, which neighbouring 2 mm voxels already show. Two outcomes:
  - If it is a copy, the two parts read together read no more than the 2 mm part alone.
  - If it is new, they read more.

  Neither this stage nor stage 243 reads the parts together.
- **Expectation** (written before the run), checked:
  - f of 20–50%: right, at the low end (medians .21 and .22).
  - Top 64 keep most of the 2 mm part and little of the 1 mm-only part: right.
  - "The 1 mm-only part's own top 64 carry little more than white noise's": wrong (.41 against .10).
  - "MTL and DGM below .035 in both scans": wrong for T1 DGM (.061); right for T1 MTL (.032), FLAIR MTL and FLAIR DGM.
  - "VENT a little": it reads .131 in T1 and .096 in FLAIR, more than a little.
  - FLAIR thick slices: no sign.
- **Limits.**
  - The reads use 64 components and stage 235's corrected readout.
  - The shares come from the training subjects.
  - The white-noise reference is one seeded draw per box.
  - The average images blur fine anatomy, because 1,121 brains never line up exactly.

#### Answered by stage 247 (17 Dec 10:19)

- "New information or a copy?": a copy. Each box's 2 mm part and 1 mm-only part read together (64 + 64 components) read
  no more than the 2 mm part alone, in either scan. T1 DGM gives .125 against .140; T1 MTL .097 against .102. So R245's
  "carries" does not lead to a 1 mm box model: stage 247's rule, fixed beforehand, keeps 2 mm.
