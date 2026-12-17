# Stage 243: rules and readings

Claimed 16 Dec 21:18 by multiview-crl (session 774476b4). FLAIR's boxes show about half of what T1's show of the medial
temporal (MTL) and deep grey (DGM) own parts (stages 223, 227, 235; `figures/t1_vs_flair/`). The user asked "would 1mm
help". The answer given: probably not, since FLAIR's limit is contrast, but no 1 mm check has read the 256 boxes, where
MTL and DGM show. A cheap check was offered, and the user said "let's do it".

### Stage 243: does 1 mm show more of the MTL and DGM own parts than 2 mm in the boxes, T1 and FLAIR read apart? (no training; one CPU job; rules written 16 Dec 21:23, before any code or result)

- **Why.**
  - The per-box T1–FLAIR code falls short of the boxes' T1 components on DGM, and FLAIR's boxes read about half of what
    T1's read of both own parts (corrected, stage 235: MTL .100 against .044, DGM .140 against .060).
  - Stage 190 found no 1 mm gain for the 16 large regions. There MTL and DGM read at most .03 at either size, because a
    region's 64 components miss small structures. The 256 boxes are where MTL and DGM show, and they have never been
    read at 1 mm.
  - A model that matches the two scans keeps what both show. A 1 mm box model is worth building only if 1 mm shows more
    of these parts in at least one scan.
- **What changes: only the voxel size.**
  - **Boxes:** stage 212's GEO256 boxes (`adni/stage212/parcels212.npz`, on stage 156's 2 mm domain of 290,818 voxels).
    At 1 mm each 2 mm voxel becomes its eight 1 mm voxels on the 1 mm bank's grid (stage 190's amendment A1: offsets
    (−1, 0, −1), from both banks' `bank_meta.json`), so each box covers the same tissue at both sizes.
  - **Scans:** `adni/bank_n4_96` (2 mm) and `adni/bank_n4_192` (1 mm; stage 157, the same subjects in the same order).
    Each scan is read alone, so T1–FLAIR alignment plays no part. (The aligned bank exists only at 2 mm; stage 227 found
    alignment changes no 2 mm box read.)
  - **Features:** per box and scan, the training subjects' top 64 principal components of the box's voxels (stage 156's
    `pcs`, unchanged), applied to stage 156's 1,019 subjects.
  - **Readout:** stage 235's corrected readout, as stage 238 uses it. The targets are honest; in each outer fold the box
    with the best training-fold score is chosen; the paired 95% interval comes from 1,000 resamples over subjects. The
    original readout is described.
  - **The 2 mm side:** stage 235's pass A box components (T1 and FLAIR), recomputed in the same job.
- **Rules.** Per group (MTL, DGM), d = the 1 mm read minus the 2 mm read of the same scan, with its paired interval.
  - **R243a, FLAIR:** "more" when d ≥ .035 and the interval is above zero; "less" when d ≤ −.035 and the interval is
    below zero; "no different" otherwise.
  - **R243b, T1:** the same.
  - The margin .035 is stage 235's: twin representations holding the same information pass .02 in about 10% of
    simulated worlds and .035 in at most 5%. Calls at .02 are described.
  - **What follows (fixed now).**
    - Any of the four calls "more": a 1 mm box model is worth proposing. A FLAIR "more" is the stronger case, because it
      raises what both scans show. The trainer work and any submission need the user's OK.
    - None "more": this check gives no reason to build a 1 mm box model.
    - The result goes to the user either way.
- **Gates** (any failure stops the job with no verdict):
  - G1: the 2 mm reads reproduce stage 235's published pass A reads of the boxes' T1 and FLAIR components (corrected and
    original designs; VENT, MTL, DGM), each within .002 (`adni/stage235/score.json`).
  - G2: stage 156's 1,019 subjects and targets rebuild exactly, and the two banks hold the same subjects in the same
    order in every split.
  - G3, stage 190's alignment check on A1's grid. For 8 training subjects per scan, the 1 mm scan averaged over each
    block's brain voxels (`adni_bank.py`'s `block_mean`) must correlate with the 2 mm scan at r ≥ .99 over the 2 mm
    brain voxels, and better than with the blocks moved by one 1 mm voxel along any axis.
  - G4: every 1 mm box holds exactly 8 times its 2 mm voxels, and no domain voxel wraps around the 1 mm box.
- **Described:**
  - VENT;
  - both rules under the original readout, and at .02;
  - the boxes chosen at each size, and the boxes' voxel counts;
  - the alignment numbers;
  - the three boxes the 2 mm reads choose (214 for MTL; 121 and 028 for DGM), each read alone at 64 and at 256
    components, both sizes and scans. 64 components may hold too little of a 1 mm box's fine detail.
- **The stand-in test must show, before any ADNI run, that the check can see a 1 mm-only signal.** On stand-in banks
  built by `adni_bank.py`'s own functions, a one-voxel checkerboard whose amplitude follows the DGM own parts is planted
  in one box of the T1 scans only; 2 mm block means cancel it. R243b must call DGM "more" and R243a must not. Without the
  planted pattern, no call may be "more".
- **Expectation (before any result), moderate confidence.**
  - R243a: "no different" for both groups. FLAIR's limit is contrast, not voxel size.
  - R243b: "no different" as well (stage 190: every read within about .01 at region level). If anything gains, T1's
    MTL is the likeliest, because the edges of small structures are blurred at 2 mm.
- **Limits.**
  - 64 components hold a box's largest variation. Fine 1 mm detail may sit beyond them, where a trained readout could
    still reach it. That is why the three boxes are also read at 256 components, although stage 165 found 256
    components read less than 64 at 2 mm.
  - FreeSurfer's targets come from 1 mm T1 scans. Their own measurement noise caps every read alike.
  - The 1 mm FLAIRs are not aligned to their T1s. Each scan is read alone, so only each scan's registration to the
    template matters, as at 2 mm.
- **Run and data.** One CPU-only Run:ai job (`burden-s243`, 32 cores, 64–128 GB), about 1–1.5 hours. It reads both
  banks and stage 156's work folder. Only `score.json`, `rules.txt` and the log come back, each checked for subject
  IDs. Files: `causal/stage243/` here; `stage243/` and `adni/stage243/` in the cluster checkout. The user's "let's do
  it" covers this one job.

#### Amendment A1 (16 Dec 21:38, before any ADNI run): the stand-in test at 112 subjects called a null "more"

- **What happened.** The first stand-in run used stage 190's size: 112 subjects, 80 of them training. Every gate
  passed, and the 2 mm reads reproduced the stand-in stage 235 report exactly. But the null world, which has no planted
  pattern and no own-part information at either size, called R243b MTL "more": +.043 [+.012, +.079].
- **Why.** Every read in that world is negative (corrected −.045 to +.002). In all six corrected comparisons, the 1 mm
  read is less negative than the 2 mm read (+.003 to +.043). So the readout loses more to noise on the 2 mm boxes'
  components than on the 1 mm boxes'. That is a property of the readout at 112 subjects, not information. Such losses
  shrink as the number of subjects grows.
- **Change (to the test only).** The stand-in worlds now have 1,019 subjects (815 training, 102 validation, 102
  test), ADNI's number. The null world must still call nothing "more" under either readout, and the planted world must
  still give R243b DGM "more" and R243a DGM not "more". The null world's largest 1 mm minus 2 mm gap is reported here.
  The ADNI rules, margin and gates are unchanged.
- **If the null world at 1,019 subjects still calls "more"**, the job is not submitted and the rule is rethought (for
  example, each size against its own shuffled-target floor), with the user told first.

#### Build (16 Dec 22:36): tests pass, dry run passes

- **Files.** `score243.py` (stage 238's scorer pattern; stage 190's grid helpers; stage 235's readout unchanged),
  `test_score243.py`, `job_s243.sh`, `submit_s243.sh`, `wait_s243.sh`.
- **Stand-in test** (`test_score243.log`; earlier runs in `test_score243_n112.log` and `test_score243_run1.log`):
  - helpers: offsets (−1, 0, −1) as `adni_bank.py` gives them; each 2 mm voxel splits into eight 1 mm voxels, and a
    voxel that would wrap stops the job; 64 components equal stage 156's `pcs` exactly; the rule calls at .035 and .02.
  - **null world, 1,019 subjects** (amendment A1): every gate passes, and the 12 reads of a stand-in stage 235 report
    are reproduced exactly. The 1 mm minus 2 mm gaps run from −.011 to +.001 (corrected: −.005 to +.001). Nothing is
    called "more".
  - **planted world**: a one-voxel checkerboard follows the DGM own parts in one T1 box. T1 DGM +.879 [+.866, +.893]
    "more"; FLAIR DGM −.002 "no different".
  - **guards**: a stopped stage 235 report, a moved stage 235 read, 1 mm ids out of order and a 2 mm bank cut one
    voxel off each stop the job.
  - **Fixed during the build**: at 1,019 subjects the planted box reached the stand-in brain's edge. A 2 mm block
    that is only part brain averages over its brain voxels alone, so the pattern would not cancel there. The pattern
    now goes only into the box's 2 mm cells that lie wholly inside the brain. The null world's code path did not
    change, so the second run checked its saved report again (`--reuse-null`).
- **Dry run** (`DRY=1 submit_s243.sh`): stage 235's `score.json` and stage 212's parcel maps on the cluster are the
  PC's. Both banks and stage 156's subject inputs exist. The imported modules match: stage 156's (`region_adni.py` as
  the cluster's recorded copy), stages 179, 190, 212, 213, 223 and 235's, and `adni_bank.py`. There is no
  `burden-s243` job, no `adni/stage243` and no log yet.
- **ADNI anchor boxes** at 2 mm: 214 holds 1,170 voxels, 121 holds 1,271 and 028 holds 1,222, so 256 components are
  well defined at both sizes.

#### Read (16 Dec 23:02): 1 mm shows no more of the MTL and DGM own parts than 2 mm, in either scan *(Narrowed 17 Dec 09:30 by stage 245: true of each box's top 64 components, which keep about 8% of its 1 mm-only detail.)*

- **Run.** `burden-s243` ran 22:36–22:59 (1,369 s, one CPU job). `run/score.json`, `run/rules.txt` and
  `run/logs/stage243.log` came back after the ID check.
- **Gates pass.**
  - G1: the 12 published reads of stage 235 reproduce exactly (largest difference 0).
  - G2: 1,019 subjects.
  - G3: alignment r 1.0000 for T1 and for FLAIR. The best one-voxel shift gives .956 and .942; the old grid gives .919
    and .885.
  - G4: every 1 mm box holds eight times its 2 mm voxels (domain 290,818 → 2,326,544 voxels).
- **Rules** (corrected readout; 1 mm read minus 2 mm read, paired 95% interval):

  | rule | group | 2 mm | 1 mm | d [interval] | call (at .02) |
  |---|---|---|---|---|---|
  | R243a FLAIR | MTL | .044 | .044 | −.000 [−.004, +.003] | no different (no different) |
  | R243a FLAIR | DGM | .060 | .060 | +.000 [−.004, +.004] | no different (no different) |
  | R243b T1 | MTL | .100 | .093 | −.007 [−.011, −.003] | no different (no different) |
  | R243b T1 | DGM | .140 | .136 | −.004 [−.009, +.001] | no different (no different) |

- **What follows** (fixed beforehand): no call is "more", so this check gives no reason to build a 1 mm box model.
- **Described.**
  - VENT: FLAIR −.014 [−.032, +.003] (.163 → .149); T1 +.001 [−.005, +.009].
  - The original readout gives the same four calls: FLAIR MTL +.001, DGM −.002; T1 MTL −.007, DGM −.003.
  - The same boxes win at both sizes: 214 for MTL; 028 and 121 for DGM.
  - The anchor boxes read alone at 64 components, 2 mm against 1 mm:
    - T1: 214 MTL .100 / .093; 028 DGM .152 / .149; 121 DGM .144 / .139.
    - FLAIR: 214 MTL .044 / .044; 028 DGM .071 / .068; 121 DGM .054 / .052.
  - At 256 components every anchor read falls at both sizes, for example T1 214 MTL .066 / .070 and T1 028 DGM
    .104 / .098. Fine detail beyond the first 64 components adds nothing at either size, as stage 165 found at 2 mm.
- **Plainly.** Each box's 1 mm image shows the same amount of medial temporal and deep grey anatomy as its 2 mm image. *(Narrowed 17 Dec 09:30 by stage 245: true of each box's top 64 components, which keep about 8% of its 1 mm-only detail.)*
  The reads differ by at most .007, the same boxes win, and T1's MTL read is even a little lower at 1 mm. ~~The finer
  image holds eight times as many voxels, each noisier, and the anatomy that separates people is already visible at
  2 mm.~~ (withdrawn 17 Dec 09:30: stage 245 finds the readout's 64 components keep about 8% of the 1 mm-only detail, and T1's 1 mm-only detail alone reads DGM .061, so the reason is the readout, not that 2 mm already shows everything) FLAIR reads about half of T1 at both sizes, so its shortfall comes from its contrast, not its voxel size.
  Stage 190 found the same for the 16 large regions.
- **Expectation** (written before the run): R243a "no different" for both groups was right, and so was R243b "no
  different". "If anything gains, T1's MTL is the likeliest" was wrong: it fell by .007.
- **Limits.** The readout sees each box's top 64 or 256 components. A model trained on 1 mm boxes could in principle
  find detail that no fixed set of components holds. Stage 207 did find content in the 1 mm whole-brain code that the
  2 mm code lacks: about 9% of its variance, only about a sixth of it linear in FreeSurfer's table. This check finds no
  sign that the boxes' 1 mm images show more of the MTL or DGM own parts. *(Narrowed 17 Dec 09:30 by stage 245: true of each box's top 64 components, which keep about 8% of its 1 mm-only detail.)*

#### Narrowed by stage 245 (17 Dec 09:30)

- Stage 245 split each 1 mm box into its 2 mm part and its 1 mm-only part. The 1 mm box's top 64 components, this
  stage's features, keep 77% of the 2 mm part's person-to-person variance but only 8% of the 1 mm-only part's. So
  this check read the 1 mm boxes almost as 2 mm boxes.
- Read alone, T1's 1 mm-only detail reads DGM .061 (R245 "carries") and MTL .032; FLAIR's reads DGM .019 and MTL −.008.
- This stage's calls stand as reads of 64 components per box. Its sentences about what 1 mm shows are narrowed where
  they stand. Whether the 1 mm-only signal adds to the 2 mm part is open (stage 245's read).
- Stage 247 (17 Dec 10:19): read beside the 2 mm part, the 1 mm-only detail adds nothing (T1 DGM .125 against .140). So
  this stage's conclusion, no 1 mm box model, stands. The reason is that what the 1 mm images add for these structures
  is already implied by the 2 mm images.
