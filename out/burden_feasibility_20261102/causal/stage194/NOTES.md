# Stage 194: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 194: in the synthetic data, does making the regional factors ADNI-sized (smaller than a voxel), or adding person-to-person anatomy, bring the crops' reads down to ADNI's level? (PC only; no training, no ADNI data; rules written 12 Dec 22:11, before any of its code and before any result; the user asked "Fundamentally what could have formed the diff between synthetic and ADNI here", I named four candidate differences and proposed this test of the first two, and the user said "Ok let's do that")

- **Why.**
  - On the synthetic main bank, each crop's 64 components read its own factor's own part well. The own part is the
    factor minus what the other six factors predict. Stage 145's unique R², lower view: temporal .68 in T, burden .50
    in L, ventricle .29 in V, thickness .29 in T and .17 in C.
  - On ADNI, the matching crops read their own group's own part at:
    - .04 for MT (medial temporal lobe);
    - .06 for PV (white-matter lesions);
    - .13 for V (ventricles);
    - −.01 for LT and .01 for CX (thickness);
    - .06 for DG (deep grey).
    These are stage 156's step A, lower view.
  - Two of the four candidate differences named to the user can be changed in the generator, one at a time:
    1. **Effect size against voxel size.**
       - Each synthetic factor moves a tissue edge by 1.5–4 voxels. That comes from the renderer's amplitudes on its
         64³ grid: temporal up to 3.8 voxels, thickness 1.9.
       - By a rough calculation, a 10% difference in hippocampal volume moves its edge by about 0.2 mm, a tenth of a
         2 mm voxel. Cortical thickness varies by less.
    2. **Other person-to-person variation.**
       - The main bank renders every subject from one phantom. Subjects differ only in the factors, each scan's
         contrast, and noise.
       - The generator's two nuisance fields are off (clean-content mode): a smooth gyral deformation and a fissure
         wiggle. Real brains vary in much else.
  - The other two candidate differences are not tested here: whether one voxel holds the same tissue in different
    people, and the labels' own error.
- **The banks.**
  - **Base recipe:** `bank.py`'s main-bank recipe (`--causal --field off --lesion-position fixed --t1-values 0.4`),
    with 2,000 training and 1,000 test subjects (16 validation subjects, unused).
  - Each bank changes that recipe in at most two ways, and no random draw changes. A subject is redrawn only when its
    lesion no longer fits its white matter.
  - **Amplitude A:** the temporal and thickness factors' amplitudes are multiplied by A, through the generator's own
    `synthetic_content_amp_scale` on z_content[6] and [5]. Brain size, ventricle, burden, asymmetry and sulcal width
    are unchanged.
  - **Nuisance K:** the two nuisance fields are on, at K times the generator's own strength (z_deformation and
    z_fissure multiplied by K). The factors keep the main bank's tanh squash. Clean-content mode would otherwise switch
    to clamping, which changes the factors too.
  - **Arms in the rule:**
    - **S0** (A = 1, K = 0): the main bank, rebuilt. It must equal the stored `bank_causal_nofield_fixedpos` exactly.
    - **S1, small effects** (A = 1/32): temporal moves an edge by at most 0.12 voxel and thickness by at most 0.06.
      That is ADNI-sized by the rough calculation above.
    - **S2, more variation** (K = 1): the generator's own nuisance strength.
    - **S3, both** (A = 1/32, K = 1).
  - **Described arms:**
    - A = 1/4 and A = 1/16 (temporal at most 0.95 and 0.24 voxel), to show where reads fall;
    - K = 3 (three times the nuisance).
- **Readout:** stage 145's step A, unchanged.
  - Stage 137's crops at revision 1 (V, L, T, C).
  - Each crop's voxels are reduced to 64 components fitted on the 2,000 training subjects (`crop_gate.crop_features`).
  - Reads are kernel R² on the test subjects (5 folds, `crop_gate.kernel_r2`).
  - A factor's own part is the factor minus its cross-fitted kernel-ridge prediction from the other six factors
    (`crop_gate.residual`).
  - The lower of the two views is taken (T1 `t1_04`, FLAIR).
  - **Pairs:** T–temporal, thickness (the better of T and C), V–ventricle, L–burden.
  - **Subjects:** the test subjects whose factor values are identical in every arm. Subjects redrawn in any arm are
    left out of every arm, and their number is reported. The rule needs at least 990 of the 1,000.
- **Checks (the stage stops if any fails):**
  - S0 equals the stored main bank exactly (training and test scans and factors);
  - at least 990 test subjects are common to every arm;
  - on all 1,000 test subjects, S0's reads reproduce stage 145's factor map within .02 on every pair (raw and own);
  - the amplitude arms (S1, A = 1/4, A = 1/16) leave V–ventricle and L–burden within .05 of S0. They do not touch
    these factors.
- **Rule R194.** A factor **collapses** in an arm when its own part reads below .10 (stage 145's line for a factor to
  show in a crop). An arm **matches ADNI** when temporal (T) and thickness (the better crop) both collapse; ADNI's
  matching crops read .04 and .01.
  - **effect size alone suffices:** S1 matches ADNI and S2 does not;
  - **other variation alone suffices:** S2 matches and S1 does not;
  - **either alone suffices:** both match;
  - **both together:** neither matches, but S3 does;
  - **neither, at these settings:** no arm matches.
- **Described:**
  - every arm's raw and own reads for every pair;
  - V–ventricle and L–burden under the nuisance arms;
  - each crop's voxel variance in each arm relative to S0 (how much variation the nuisance adds);
  - the reads against A (1, 1/4, 1/16, 1/32), with each factor's largest edge movement in voxels.
- **What follows.**
  - "Effect size alone": ADNI-sized regional effects are invisible to this readout even in clean phantom images, so
    the synthetic factors' size is enough to make the synthetic results look better than ADNI's. Synthetic tests meant
    to predict ADNI would need ADNI-sized factors.
  - "Other variation alone" or "both together": the synthetic data lacks variation that, by itself or with small
    effects, hides the regional factors.
  - "Neither": the gap lies in what this test leaves unchanged (correspondence across people, the labels, or something
    the generator does not model).
  - Whatever the verdict, the next step goes to the user.
- **Expectation** (before any result; confidence moderate): S1 matches ADNI and S2 does not, so "effect size alone
  suffices".
  - With temporal and thickness moving edges by about a tenth of a voxel, while brain size moves them by up to 3
    voxels, I expect both own parts to fall below .10.
  - The nuisance should lower temporal and thickness without taking temporal below .10. In stage 165, a 2-voxel shift
    cost the crops about .19.
  - This differs from what I told the user ("1 and 2 together"). That bet was about ADNI as a whole, made before I
    looked at stage 145's baseline numbers and the renderer's amplitudes.
- **Limits (before any result):**
  - One generator. Its nuisance is smooth shape variation at the generator's own strength (and three times it), not
    individual folding at a structure's scale.
  - The ventricle is protected from the nuisance by design: `--synthetic-identifiable-ventricle` reads it off the
    undeformed radius. So V cannot respond to the nuisance.
  - The ADNI-sized amplitude rests on a rough calculation. The described amplitudes show how much the result depends
    on it.
  - The readout is the crops' 64 components with a kernel, as in stages 145, 165 and 190, with no trained code. Stage
    179 found trained blocks no different from components on ADNI.
  - Correspondence and the labels (the other two candidate differences) are untested.
- **Run and data.**
  - On the PC, CPU only. No ADNI data is used, and nothing leaves the PC.
  - The banks (about 3 GB each) go in this session's scratchpad. They are temporary and rebuild exactly from the code.
  - Files go under `causal/stage194/`.
- **Amendment A1, 12 Dec 22:39: each arm is read on its own test subjects.** Written after the stand-in test and before any full-size bank was built or read.
  - **What happened.** In the stand-in (32 test subjects), the generator redrew 1 subject in each nuisance arm (S2, S3, K = 3), because its lesion no longer fitted the deformed white matter. At full size that could be about 30 of 1,000, so the 990-subject requirement could stop the stage for a reason unrelated to the question.
  - **What changes.** Each arm is read on all 1,000 of its own test subjects, with its own factor values: its own parts are computed from its own factors. The number of subjects whose factor values differ from S0's is reported for each arm. The 990-subject requirement is withdrawn. S0's reads on its 1,000 subjects are also the parity check against stage 145.
  - **Why this is enough.** R194 compares each arm with a fixed line (.10), not with S0 subject by subject. A redrawn subject comes from the same generator, so a few per cent of them change the sample, not the question.
  - **Unchanged:** the arms, the readout, R194, the other checks (the untouched check compares S0 and the amplitude arms, each on its own subjects), the expectation and the limits.
- **Built 12 Dec 23:12, before any full-size read.** Hashes: fd171fe8be47 build194.py; 7db9b82d7f84 score194.py; 6bd77ae3164a test_score194.py; b1647e4ed598 run194.sh.
  - `test_score194.py` passes (`test_score194.log`), on small stand-in banks (64 training, 32 test subjects), with no ADNI data:
    - **Hooks:** with A = 0, the temporal and thickness latents change no tissue, while the ventricle latent still does. With K = 1, the nuisance fields change the tissue, and with the fields set to zero the tissue equals the main bank's, so K changes nothing else. K = 2 renders as K = 1 with both fields doubled.
    - **S0:** the stand-in equals the stored main bank's first rows exactly.
    - **End to end:** the scorer runs and its rules print. The reads at n = 32 mean nothing; parity with stage 145 and the untouched check are computed but enforced only at full size.
    - **Verdicts:** pass at the line. **Redrawn rows:** counted in their own arm only.
  - **Test runs:** the first run stopped at the S0 check because of a bug in the stand-in comparison: it compared 32 rows with 100. The full-size comparison was never affected. That was fixed, and the second run passed. A1 then changed the scorer, and the third run passed (`test_score194_run1.log`, `test_score194_run2.log`, `test_score194.log`).
  - **Banks:** the seven full-size banks are being built one at a time in the scratchpad, `build194.py` unchanged since the hooks test. Scoring (`run194.sh`) starts when all seven exist.

#### Reading, 12 Dec 23:38 (banks built 22:41–23:32; scored 23:34–23:37; the rules above and amendment A1 are unchanged)

- **Checks passed:**
  - S0 equals the stored main bank exactly (training and test scans and factors);
  - S0 reproduces stage 145's factor map to .0000 on every pair, raw and own;
  - the amplitude arms move V–ventricle and L–burden by at most .007.
- **Redrawn test subjects** (factor values differ from S0's): 1 in each amplitude arm; 11 in each nuisance arm (S2, S3, K = 3).
- **R194: effect size alone suffices.** Own part, lower view (raw in brackets):
  - **S1, small effects:** temporal −.00 (.26), thickness −.00 (T .66, C .69). It **matches ADNI** (.04 and .01).
  - **S2, more variation:** temporal .29 (.66), thickness .05 (T .61, C .76). It **does not match**: temporal stays above .10.
  - **S3, both:** temporal −.00 (.15), thickness −.01 (T .42, C .53). It **matches**.
  - S0 for reference: temporal .68 (.89), thickness .29 (T .82, C .91).
- **Described:**
  - **Reads against amplitude** (own part; each factor's largest edge movement in voxels):

    | A | temporal own (edge) | thickness own (edge) |
    |---|---|---|
    | 1 | .68 (3.8) | .29 (1.9) |
    | 1/4 | .25 (0.94) | −.01 (0.47) |
    | 1/16 | −.01 (0.24) | −.00 (0.12) |
    | 1/32 | −.00 (0.12) | −.00 (0.06) |

    Temporal's own part is still .25 when its edge moves about one voxel and gone at a quarter voxel. Thickness's is gone by half a voxel.
  - **Untouched factors:** V–ventricle and L–burden are unchanged by the amplitude arms (.28–.29 and .50).
  - **Under the nuisance:**
    - L–burden falls to .21 (S2) and .06 (K = 3). The fixed-site lesion moves with the deformed white matter while the L crop stays put.
    - V–ventricle falls only to .27 and .23. At K = 3, the fissure wiggle reaches the V crop: its FLAIR variance rises to 1.29 times S0's.
  - **K = 3** (three times the nuisance, described only): temporal −.01, thickness −.02. Strong enough other variation also removes them.
  - **Raw against own:** in S1, the T crop still reads raw temporal at .26 but its own part at 0. The raw read comes through factors linked to temporal in the generator's causal graph that stay visible, such as sulcal width, which temporal drives. ADNI's MT crop shows the same pattern: raw MTL .26, own part .04.
  - **Crop voxel variance:** the generator's own nuisance (S2) adds up to 15% to the T, C and L crops; K = 3 adds up to 57%.
- **Expectation:** "S1 matches, S2 does not" was met, and so was "temporal stays above .10 under the nuisance" (.29). Thickness under S2 (.05) was not predicted.
- **What it means.**
  - When the synthetic temporal and thickness factors are ADNI-sized (edges moving about a tenth of a voxel), the crops read their own parts at zero, as ADNI's crops do. Everything else is left unchanged.
  - The synthetic factors' size alone is therefore enough to produce the synthetic-versus-ADNI difference for these structures. The synthetic factors move edges by 2–4 voxels; the reads are gone by a quarter of a voxel (thickness by half a voxel).
  - Other variation also lowers the reads (S2), and at three times the generator's strength it removes them by itself (K = 3). ADNI has both. This stage shows that effect size is sufficient; it does not show that other variation plays no part.
  - This also fits stage 190: going from 2 mm to 1 mm doubles an edge movement measured in voxels, from about 0.1 to about 0.2 voxel, which is still below where the reads return.
  - Sub-voxel effects are not unreadable in principle. FreeSurfer and SynthSeg measure them by finding each structure's boundary (stage 191). They are unreadable to region-wide intensity patterns, which is what the components, and by stage 179 the trained blocks, provide.
- **Limits:** as written before the result. The ADNI-sized amplitude rests on a rough calculation, but even a generous ADNI estimate (about 0.2 voxel at 1 mm) sits at or below the point where the synthetic reads are already gone (0.24 voxel). One generator; correspondence and the labels are untested.
- **What follows:** the next step goes to the user. Synthetic tests meant to predict ADNI need ADNI-sized factors. Reading structure-specific anatomy on ADNI needs a readout that locates boundaries, not region-wide patterns at any voxel size.
- **Results:** `score.json` (4f09dff15a22), `rules.txt` (ee2068563242), `logs/run194.log` (82957e465c97). The banks (about 22 GB) are in the session scratchpad.
