# Stage 254: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

Claimed 17 Dec 16:38 by desktop session 28783079. The user asked whether stage 234's multi-level idea can work, then
"re-evaluate the implementation and tell me if any improvements can be made. if not, write the rules". Three weaknesses
were reported, and the user said "Write the rules".

### Stage 254: does the readout shared since stage 212 understate ADNI's box reads, and with it repaired, do the middle-sized parcels around a box add to the box and the whole brain? (no training; one CPU Run:ai job; rules written 17 Dec 17:00, before any of its scoring code and before any ADNI result)

- **Terms.**
  - **Own part:** a FreeSurfer measure minus what the other measure groups predict of it (stage 156).
  - **Box:** one of stage 212's 256 grid boxes. **Chain:** the box, the 64-, 16- and 4-parcel that contain it, and the
    whole brain (stage 234's pyramid).
  - **Block:** 64 components of one parcel's voxels.
  - **Readout:** the cross-fitted kernel ridge that predicts a measure from blocks. Its **settings** are gamma (how
    fast two subjects stop counting as alike) and alpha (how strongly the fit is smoothed).
- **Why.** Stage 234 closed the trained pyramid: beside the box and the whole brain, the middle scales added at most
  .02. On 17 Dec its scorer was re-read and tested on made-up data (`pilot/`). Three weaknesses:
  1. **The settings stop too early.** On stage 234's own noise generator (`grid234.py`, 6 repeats) every fit on 64
     features chose the smallest gamma and the largest alpha on offer. A wider grid reads .128 where the old one reads
     .112. Adding 64 useless features costs .020 with the old grid and .007 with the wider one (`noise_grid.py`, 16
     repeats). On ADNI, 64 more components cost .019 (MTL) and .022 (DGM): the size the old grid makes by itself.
  2. **One box reads both sides.** MTL has 12 measures and DGM 8, half of them left and half right, but one box is
     chosen for the whole group. MTL's is always box 214, on the left. Its 64-parcel holds no right-side voxel, and its
     16-parcel holds one (224) of the three right-side boxes that read MTL best (184, 224, 145). DGM's left and right
     boxes (028, 121) meet only in the 4-parcel.
  3. **One kernel over every scale, and a swap in place of an addition.** Every feature counted alike, and stage 234's
     pyramid arm gave up 48 whole-brain components to make room for the middle scales.
- **Where else the old readout is used.** `score212.fast_reads` and stage 235's `core235` both take `crop_gate.GRID`.
  So the box reads of stages 212 to 247 that use either share weakness 1. Stages 230 (scorer written, not submitted) and 252
  (running) use it too.
- **Plain explanations, named first.**
  - **For R254a:** the made-up targets are linear in the features, and the wider grid allows nearly linear fits. If
    ADNI's are curved, the old settings may lose nothing. And the two sides vary together (box 121, on the right, reads
    the left putamen best; stage 221), so a box per measure may add little.
  - **For R254b:** three more blocks are more brain, whatever their scale. Arm Y separates the two.
- **Data, subjects, targets.**
  - `adni/bank_n4_96_coreg`; its 1,112 training subjects for every component fit; stage 227's 1,014 matched subjects.
  - Own parts and their training targets as stage 235's corrected read (`core235`: the same five outer folds, the
    fitting rows' targets from bases that never saw them).
  - T1 is ruled. FLAIR is read in the same way and described.
- **Groups ruled: MTL, DGM and VENT** (12, 8 and 6 measures). VENT is the fair chance for the middle scales: the
  ventricles span many boxes, and stage 234's best 16-parcel reads their own part at .244 against the best box's .176.
  - **Lobar thickness is described, not ruled.** It was proposed to the user as the spread-out group, but at 2 mm even
    its raw measures read only .02–.07 from anatomical crops in the weaker scan (stage 165), so a gain from scale
    could hardly show there.
- **The two readers.**
  - **O, the old reader:** stage 235's corrected read, unchanged (its grid; one box per group).
  - **N, the repaired reader:**
    - **Settings:** gamma in {.0003, .001, .003, .01}, alpha in {.001, .01, .1, 1, 3, 10, 30, 100}. Gammas of .03 and
      above are dropped: two subjects' squared distance over 64 even components is about 128, so at .03 they count as
      alike by about .02, and the fit knows little beyond each subject itself.
    - **Scaling:** *even* (every component to the same spread, as O) or *kept* (each block divided by one number, so
      its leading components count more). One scaling for all blocks of a fit.
    - **One kernel per block, joined by weights** for (box, whole brain, extra): every triple of multiples of 1/4 that
      sums to 1 (15 triples). The extra weight is split evenly over the arm's three extra blocks. One gamma for all.
    - **Chosen per measure:** in each outer fold, each measure takes the box, scaling, gamma, alpha and weights with
      the best mean R² over three inner folds of the fitting rows. Held-out rows enter no choice. Ties go to fewer
      blocks, then to the larger alpha.
    - A group's read is stage 156's: R² per measure, weighted by the own parts' variances.
- **Arms under N.**
  - **B:** the box's block (weights 1, 0, 0).
  - **X:** the box and the whole brain's first block (the five triples with no extra weight).
  - **P:** X, and as extra blocks the box's 64-, 16- and 4-parcel (64 components each). Every choice open to X is open
    to P, so P − X is what the middle scales add, less the cost of a wider search.
  - **Y:** X, and as extra blocks the whole brain's components 65–128, 129–192 and 193–256. The same number of blocks,
    features and choices as P, with no middle scale.
- **Rule R254a, does the old reader understate?** (T1 own parts, the box alone: N on B against O; each group)
  - **"understates"** if N − O is at least .02 with its interval above zero;
  - **"the repair costs"** if N − O is at most −.02 with its interval below zero;
  - **"reads as much"** if the interval's upper end is under .02 and the line above does not apply;
  - otherwise **"unresolved"**.
- **Rule R254b, do the middle scales add?** (T1 own parts, reader N; each group; m from the noise check)
  - **"the middle scales add"** if P − X is at least m with its interval above zero, and P − Y's interval is above
    zero;
  - **"more of the brain, not scale"** if P − X passes and P − Y's interval is not above zero;
  - **"no gain of m"** if P − X's interval has its upper end under m;
  - otherwise **"unresolved"**.
  - **For the pyramid as a whole:** **reopened** if the middle scales add in at least one group; **closed** if every
    group reads "no gain of m" or "more of the brain, not scale"; otherwise **not settled**.
- **Intervals:** paired over subjects, 1,000 resamples, seed 254, the folds and choices held fixed.
- **Noise check before the scorer is built** (`noise254.py`, made-up data, the PC; its results go in this file before
  any ADNI result).
  - n = 1,014; three groups of four measures (two left, two right) at the level of ADNI's own parts; three candidate
    boxes (left, right, noise), each with its chain; the whole reader N, every choice included.
  - **60 null repeats** (no extra block holds anything): **m** is the larger of .02 and the 95th percentile, over
    repeats, of the largest P − X among the three groups whose interval is above zero. The floor of .02 is a judgement:
    a smaller gain would not justify training a pyramid.
  - **30 planted repeats** (the 16-parcel holds a part of the target the box and the whole brain lack, worth about
    .03): how often R254b reads "the middle scales add".
  - **If that is under half, or if fewer than half of the nulls read "no gain of m",** the rules go back to the user
    before anything is submitted.
  - R254a's margin is .02 by judgement. The check reports N − O where the measures hold no signal at all; if its 95th
    percentile is above .02, that becomes R254a's margin.
  - At the pilot's speed the check takes about 7 hours on 8 of the PC's CPUs.
- **Known before these rules.**
  - Stage 234's reads (T1 own, P − X: MTL +.010, DGM +.007, VENT +.008) and stage 241's (the whole brain still adds to
    DGM, +.030; MTL closed; its folder holds the results, its row still says pending).
  - **The pilot** (`pilot/pilot254.py`; one chain, one scaling, no choice of box; 12 repeats each). Null: P − X −.001
    (SD .001, intervals .005 wide); useless blocks no longer cost anything, and "no gain of .02" is read in 12 of 12.
    Planted: P − X +.027 (SD .007), called in 11 of 12. So the rule can be decided either way. The choice among 256
    boxes is not in the pilot and can only add noise.
  - `reader_sim.py` (6 repeats; left and right made independent, which overstates it): one box per group reads .036, a
    box per measure .114. Keeping the components' own scale reads .128 against .112.
  - No ADNI read with reader N exists.
- **Gates** (any failure stops the job with no verdict).
  - G1: O reproduces stage 235's corrected T1 and FLAIR box reads (VENT, MTL, DGM) within .002.
  - G2: stage 234's own code on its own targets reproduces its T1 own reads for B, W, X and P within .002, and its
    pyramid's parcel counts exactly.
  - G3: on boxes 214, 028 and 121, N held to O's settings, even scaling and one block gives O's predictions within 1e-6:
    the two readers differ only by what is declared here.
  - G4: every feature is finite and every arm has the blocks written here.
- **Described, not ruled.**
  - **The settings chosen,** for O and N: how often each lands at an end of its grid. This shows whether weakness 1 holds
    on ADNI. If N chooses alpha 100 in more than a tenth of its fits, its own grid stops too early, and both rules are
    reported with that beside them.
  - The repair split in two: the new settings with one box per group, and the old settings with a box per measure.
  - X − B (the whole brain beside the box) and P − B; Y − X; the weights chosen.
  - Each measure's read and the side of the box it chose (where the box has any weight). With 26 measures, about one
    interval in twenty clears zero by chance, so none is read as a finding.
  - Raw measures; FLAIR; lobar thickness and white-matter hypointensities.
- **Expectation** (before any ADNI result).
  - **R254a:** DGM "understates" (about 3 in 5: both sides can be read), MTL less likely (2 in 5), VENT about even. The
    settings alone are worth about .01–.02.
  - **R254b:** MTL and DGM "no gain of m" (a middle-scale gain in either: about 1 in 10). VENT the same, with less
    confidence (a gain: about 1 in 4).
  - **The pyramid: closed** (about 2 in 3).
- **What follows** (fixed now; the user decides each).
  - **R254a "understates" in MTL or DGM:** reader N is proposed as the standard readout, and a separate stage re-reads
    the verdicts that compare representations of different kind or width (per-box codes against components, 1 mm
    against 2 mm, the whole-brain gain). Until then those verdicts carry a note. Nothing earlier is reworded here.
  - **R254a otherwise:** the earlier reads stand, and weakness 1 belongs to the made-up data.
  - **The pyramid reopened:** the entry in HANDOFF section 9 is withdrawn, and rules for a trained multi-level code can
    be proposed. They need a label-free width for each level first: stage 221's rule failed its control, and stage
    239's could not measure the boxes.
  - **The pyramid closed:** the entry stands, now on the repaired reader, and the question is not raised again without
    a new kind of feature. The design stays two levels, the box and the whole brain.
  - **Not settled:** reported as such; no further readout stage on this question.
- **Limits** (before any result).
  - It reads fixed components. It says what they hold at each scale, not what a network trained across scales could
    learn.
  - Components keep what varies most. What they miss (most 1 mm detail, stage 245) no reader here can find.
  - A box can sit at the edge of its parent, because the parcels come from k-means and are not centred on the box.
  - A left and a right box are never read together for one measure. Stage 230's arm M (four boxes together) asks that.
  - The noise check models 3 candidate boxes, not 256.
- **The stand-in test must show, before any ADNI run:**
  - N held to O's settings equals O; X with no whole-brain weight equals B;
  - a target held only by the middle parcels is read by P and not by X or Y, and reads "the middle scales add";
  - a target held only by the whole brain's later components is read by Y and not by P, and P − X does not pass;
  - with left and right targets in two separate boxes, a box per measure reads both and one box per group does not;
  - with noise in the extra blocks, P reads within .005 of X;
  - each gate stops the job; no ID-like string is in the report.
  - A faster way to compute the same fits may be used if the test shows equal predictions to 1e-6.
- **Data rule.** Per-subject data stays on the cluster. Only `score.json`, `rules.txt` and the log come back, each
  checked for subject IDs. The noise check and the tests use made-up data on the PC.
- **Run.** One CPU-only Run:ai job (`burden-s254`, 32 cores, 64–128 GB), submitted only with the user's OK. By the
  pilot's speed on the busy PC it takes about 2 to 4 hours; the stand-in test will time it. Files under
  `causal/stage254/` here, and `stage254/` and `adni/stage254/` in the cluster checkout.

#### The noise check started (17 Dec 17:11, this session; the user: "Start the check"; made-up data only)

- **Files** (sha256, first 12): `core254.py` 0bb232f0c30d (reader N), `noise254.py` 06314cf36c7f, `test_core254.py` 72852e2b1d56,
  `run_noise254.sh` 9b16cbef1c10.
- **The reader's tests pass** (`test_core254.log`): N held to O's settings equals `core235.reads_folds` (largest
  difference 2.5e-14); X with no whole-brain weight is B; the joint kernel equals the weighted sum written by hand; a
  target held only by P's extra blocks is read by P alone (.36), one held only by Y's by Y alone (.35); left and right in
  two boxes read .47 and .46 with a box per measure, .28 and .16 with one box per group.
  - One assertion of mine was wrong on the first run and was corrected: under one box per group the folds can disagree
    on the box, so each side still reads a little. The reader did not change.
- **Choices the rules left open,** made before the full run:
  - left and right measures are correlated .5, since ADNI's two sides vary together;
  - the whole brain's first block holds a small part of every measure, so X beats B by about .02, as for ADNI's DGM;
  - Y's three blocks are shared by the candidate boxes, as they will be on ADNI. P's are each box's own.
- **The planted strength was raised before the full run** (.22 to .245). In a trial of three planted repeats the gain came out
  at .023, under the .03 the rules name. The trial's files are not used; every repeat is run again.
- **The trial's three nulls** read P − X −.002 and "no gain of m" in all nine groups.
- **Run:** 60 null, 30 planted and 60 no-signal repeats, 8 workers (`noise254.pid`, `noise254.log`, one file per repeat in
  `noise/`; rerunning `run_noise254.sh` resumes). A repeat takes about 8 minutes, so it should end about 19:00, not after
  the 7 hours estimated from the pilot. `noise254.txt` will hold the result.

#### The margins (17 Dec 19:44, from `noise254.py`, before the scorer is built and before any ADNI result)

- **m = .02** (R254b) **and .02** (R254a): the noise is far under both floors, so the floors stand.
  - 60 null repeats: the largest P − X in any group was +.005. One repeat in 60 had an interval above zero.
  - 60 no-signal repeats: the largest N − O was +.008; its 95th percentile, counted as the rules say, is 0.
- **The rules can decide, so they do not go back to the user.**
  - Null: "no gain of m" in all 180 groups. P − X −.002 (SD .002, intervals .005 wide).
  - Planted (P − X +.029, SD .006): "the middle scales add" in 85 of 90 groups (94%), and in at least two of the three
    groups in every repeat. The five misses gained .017–.019, just under m, and read "unresolved".
- **What it can and cannot see.** With a real gain the intervals are about .021 wide, against .005 without one. So a true
  gain near .03 is called; one near .02 is called about half the time; one near .01, the size of stage 234's reads, can
  read "no gain of m" or "unresolved".
- **The whole brain's planted part is found too:** X − B +.022 in the null world.
- **The settings no longer sit at the end of their grid:** alpha 100 is chosen in none of the fits where there is signal
  (44% where there is none, as it should be). Both scalings are used about equally.
- N − O is +.064 here, with no bearing on ADNI: the made-up groups need both sides' boxes by construction.
- **Run:** 17:11–19:44, 150 repeats, no errors. A repeat took 12.5 minutes, not 8, because the PC was busier. Margins and
  shares were recomputed from the repeats' files by separate code and agree. From this speed the ADNI job should take
  about 1 to 1.5 hours on 32 cores, not 2 to 4.
- **Next:** build the scorer and its stand-in test, on the user's word. Submission needs the user's OK.

#### The scorer built (17 Dec 20:17, this session; the user: "Build it"; nothing submitted, no ADNI read)

- **Files** (sha256, first 12): `score254.py` ae110d47b0ef, `test_score254.py` 1e9e6cae342f, `job_s254.sh` 4a68dd6a0836,
  `submit_s254.sh` 1a749b58fda5, `wait_s254.sh` ad4c38810a9a. `core254.py` is unchanged (0bb232f0c30d).
- **The stand-in test passes** (`test_score254.log`, 15.5 minutes on 12 CPUs). At n = 1,014, through the scorer's own code:
  - a target only in the middle parcels: P reads it .50, X and Y none of it, and R254b says "the middle scales add";
  - a target only in the whole brain's later components: Y reads it .52, P none of it; "no gain of m";
  - left and right in two boxes: a box per measure reads all six at .49–.52; one box per group reads .40 and .10;
  - noise in every extra block: P − X is −.002, −.002 and −.001.
- **End to end at n = 109** (stage 235's stand-in world, stage 234's test report on it): G1 and G2 reproduce both stages
  within 1e-15, G3 holds within 1e-13, every comparison is its reads' difference, no ID-like string. Its verdicts mean
  nothing.
- **Every gate stops the job and leaves no reads or verdict:** a moved stage 235 read (T1), noise for FLAIR (stops at FLAIR,
  with T1 passing), a moved stage 234 read, a changed pyramid, a moved reader, a value that is not finite, a missing
  block. So do stopped or incomplete reports, another subject count and a reordered bank.
- **Choices in the code that the rules left open:**
  - G4 is checked before a box is read, G2 before any N read, and G1 after T1's reads. A G1 failure costs T1's time.
  - G3 is ruled on the three boxes the rules name and reported for all 256.
  - "Alpha 100 in more than a tenth of its fits" counts the three ruled groups' own parts, arm by arm. Measures nothing can
    read choose alpha 100 rightly, so the share among measures that read above .02 is printed beside it.
  - A box is left or right when its centre lies more than 3 voxels (6 mm) from the domain's middle; 214 and 028 come out
    left and 121 right, as known.
- **Time:** one box with its chain took 3.3 minutes at the real size on the PC, so 512 boxes on 30 workers take about an
  hour; with G2 and the rest, 1 to 1.5 hours.
- **Dry run passes** (`DRY=1 submit_s254.sh`; read-only): tests newer than the code, stage 234's and 235's reports, the parcel
  maps and every module equal to the PC's, every input present, no `burden-s254` job, no earlier results.
- **The stand-in world** was copied from stages 241's and 234's test folders (made-up data). To rebuild it: stage 235's
  `test_score235.py`, then stage 234's `test_score234.py`, in one folder each; `test_score254.py` names the files.
- **Next:** submit with `submit_s254.sh`, on the user's OK.

#### Submitted (17 Dec 20:24, this session; the user: "Submit it")

- **Job:** `burden-s254`, CPU-only, 32 cores, started 20:24 on dgxa100-d. The cluster's `core254.py` (0bb232f0c30d),
  `score254.py` (ae110d47b0ef) and `job_s254.sh` (4a68dd6a0836) were checked by checksum after the copy.
- **Passed by 20:30:** 1,014 matched subjects, the pyramid is stage 234's, and G2 (stage 234's T1 own reads within 4.4e-16).
  G3, G4 and G1 come with each source's reads.
- **Watcher:** `wait_s254.sh` on the PC (`run/wait.pid`, `run/wait.log`) copies back `score.json`, `rules.txt` and the log,
  each checked for subject IDs.
- **Next:** read `run/rules.txt` against the rules above.

#### The result (17 Dec 21:22, this session; the job ran 20:24–21:16; `run/score.json`, `run/rules.txt`)

- **Gates pass.** G1 within 1.3e-15 (T1 and FLAIR), G2 within 4.4e-16 with the same pyramid, G3 within 5.3e-13, G4. The
  verdicts were recomputed from `score.json` by separate code and agree. No subject ID in any file that came back.
- **R254a: the old readout understates, in all three groups** (T1 own parts, the box alone).

  | group | O | N | N − O | new settings alone | a box per measure alone |
  |---|---|---|---|---|---|
  | MTL | .107 | .160 | +.054 [+.039, +.068] | +.027 | +.027 |
  | DGM | .144 | .179 | +.035 [+.016, +.054] | +.024 | +.023 |
  | VENT | .182 | .374 | +.192 [+.169, +.215] | +.019 | +.165 |

  - Weakness 1 holds on ADNI: O takes its largest alpha in 87% of fits; N takes alpha 100 in none.
  - VENT is mostly the choice of box: O reads the lateral and inferior lateral ventricles at about 0, N at .19 to .33.
  - FLAIR (described): MTL +.017, DGM +.016, VENT +.189.
- **R254b: the middle scales add in DGM only.** MTL P − X +.006 [−.001, +.012] and VENT −.003 [−.019, +.013]: "no gain of m".
  DGM +.029 [+.016, +.042], and against Y +.039 [+.023, +.053]: "the middle scales add".
- **The pyramid: reopened,** by the rule (one group is enough). This was not expected: "closed" had about 2 in 3, a gain in
  MTL or DGM about 1 in 10.
- **Where the DGM gain sits (described, after the verdict).** It is the caudate, and nothing else.
  - T1 P − X: right caudate +.182 (.111 to .292), left +.045 (.168 to .213); the other six DGM measures average −.004.
    FLAIR: left +.068, right +.043; the other six +.004.
  - **The plain explanation fits: the box borders cut the caudate up** (`caudate254.py`, majority maps of 240
    segmentations). No box holds more than 32% of either caudate. The 64-parcel holds 95% of the right one and 64% of the
    left one, the same order as the gains. Pallidum and putamen sit 62–95% in one box and gain nothing. The thalamus sits
    53–68% in one box, its 64-parcel holds hardly more (57–69%), and it gains nothing.
  - So the result supports rejoining a structure the grid cut up. It does not show that scale as such matters. Boxes that
    overlap, or a box read with its neighbours, might do the same. Nothing here tests that.
- **A gap in these rules: N's own grid stops too early on gamma.** N takes its largest gamma (.01) in 65–82% of T1 fits and
  63–68% of FLAIR fits. The rules flagged only alpha, so `rules.txt` says "not at its end", which is right for alpha only.
  N may still understate, and P − X could move with a wider grid. A standard reader needs larger gammas first.
- **Other described reads.** The whole brain beside the box adds under N too: T1 X − B MTL +.011, DGM +.059, VENT +.027.
  Further whole-brain components add nothing in the ruled groups (Y − X −.009 to −.002). Lobar thickness stays low (B .016,
  Y .053).
- **What follows, by the rules; the user decides each.**
  - Reader N, with a wider gamma grid, is proposed as the standard readout, and a separate stage re-reads the verdicts that
    compare representations of different kind or width. Until then they carry a note. The nearest are stage 252's
    (pretrained networks against the T1 box: its MTL bar of .100 is an old-reader number, and the box alone reads .160
    under N) and stage 256's (submitted, the same readout). What the networks read under N is unknown.
  - The section 9 entry of HANDOFF no longer stands. Rules for a trained multi-level code can be proposed, after a
    label-free width per level. The caudate finding asks a cheaper question first: do overlapping boxes do the same?
