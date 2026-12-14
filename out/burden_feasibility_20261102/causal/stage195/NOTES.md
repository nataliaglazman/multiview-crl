# Stage 195: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 195: in the synthetic data, do warp stretch maps (each scan nonlinearly registered to a common template) read the ADNI-sized temporal and thickness factors that the scans' intensities cannot? (PC only; no training, no ADNI data; rules written 13 Dec 00:11, before any of its code and before any result; the user asked "is there nothing else we can do then?", I proposed changing what the codes see (the stretch of a nonlinear warp to a template, as in tensor-based morphometry), starting with this synthetic check, and the user said "Yeah")

- **Why.**
  - Stage 194: when the synthetic temporal and thickness factors move tissue edges by about a tenth of a voxel (A = 1/32, ADNI-sized), the crops' intensity components read their own parts at zero (temporal −.00, thickness −.00), as on ADNI.
  - The scans are only rigidly aligned, so a factor's size shows only as an edge displaced by part of a voxel.
  - After a nonlinear warp onto a common template, a size difference moves into the warp. The warp's local stretch (the log of its Jacobian determinant) is a smooth map that covers the whole structure, not only its edge. Tensor-based morphometry reads regional volume this way, and it needs no labels: the registration uses only the images.
  - The question: does the stretch map carry what the intensities lose?
- **The banks:** stage 194's banks, unchanged (scratchpad, `bank194/`).
  - **In the rule:** S1 (A = 1/32: temporal moves an edge by at most 0.12 voxel, thickness by at most 0.06).
  - **Described:** S0 (A = 1), A = 1/4, A = 1/16, and S3 (A = 1/32 with the generator's nuisance fields, the most ADNI-like bank).
  - Each arm is read on its own 1,000 test subjects with its own factors, as in stage 194's A1.
- **The stretch maps** (T1 view, `t1_04`, only).
  - **Image for registration:** each scan plus 1 inside the brain (its nonzero voxels), 0 outside. This keeps the background apart from tissue, whose stored values straddle 0. A trial registration before these rules, made only for timing, showed the background problem and that one registration takes about 4 s.
  - **Template** (built from S0's training scans only):
    - the voxelwise mean of the first 200 training scans;
    - then two rounds of registering those 200 scans to the current template and averaging the warped scans (the usual way to sharpen a population average).
    - One template serves every arm.
  - **Registration:** NiftyReg 1.5.78's `reg_f3d`, with the template as reference and each scan as floating image. Its defaults are kept: normalised mutual information, control points every 5 voxels, bending energy .001, first-order penalty .01, 3 levels, 150 iterations. One thread per registration, 16 at a time.
  - **Stretch map:** `reg_jacobian -jacL`, the log Jacobian determinant on the template's grid. Above 0 means the scan's tissue is larger there than the template's.
  - The 2,000 training and 1,000 test scans of each arm are registered.
- **Readout:** stage 145's step A on the stretch maps, otherwise unchanged.
  - Stage 137's crops at revision 1 (V, L, T, C), on the template's grid, which is the phantom's frame.
  - 64 components fitted on the 2,000 training maps; kernel R² on the 1,000 test subjects (`crop_gate`).
  - A factor's own part is the factor minus its cross-fitted prediction from the other six.
  - **Pairs:** T–temporal, thickness (the better of T and C), V–ventricle, L–burden. There is one view, so no lower view is taken.
- **Checks (the stage stops if any fails):**
  - **The warp tracks the anatomy:** in S0, brain size's raw value reads at least .50 from the stretch maps in C. Brain size stretches the whole brain by up to about 50% in volume, so a working registration must show it.
  - Every map is finite inside the crops.
- **Rule R195.** In S1, the stretch maps **recover** a factor when its own part reads at least .10 from them (stage 145's line for a factor to show in a crop). Stage 194's intensity reads there were −.00 for both factors.
  - **they recover ADNI-sized anatomy:** temporal (T) and thickness (the better crop) both recover;
  - **partly:** one recovers (named);
  - **they do not:** neither recovers.
- **Described:**
  - every arm's raw and own reads from the stretch maps, for every pair;
  - stage 194's intensity reads beside them, both T1 alone and the lower view;
  - registration quality: the correlation, inside the template's brain, between the template and each warped scan, against the unwarped scan;
  - S3: do the stretch maps still read the factors when the nuisance fields also bend the anatomy?
- **What follows.**
  - "They recover" or "partly": the route is worth testing on ADNI. Nonlinearly register the ~1,000 subjects on the cluster (a CPU job, needing the user's OK), then read the hippocampus and deep grey own parts from the stretch maps' regions. Stage 191's segmenter agreement (.5–.7) is the bar.
  - "They do not": this registration cannot recover sub-voxel factors on the phantom, and ADNI needs a different route.
  - Either way the user decides.
- **Expectation** (before any result; confidence low): **partly, temporal recovered and thickness not.**
  - Temporal shrinks a bump about 13 voxels wide. Even at a tenth of a voxel, that is a local stretch of a few per cent spread over many control points, which a registration can integrate.
  - Thickness at A = 1/32 moves the outer grey-matter edge by at most 0.06 voxel, a thinner, smaller signal in a shell only a few voxels deep.
- **Limits (before any result):**
  - The phantom's tissue edges are hard, with no partial volume, and every scan has noise. Real MRI's partial volume makes sub-voxel registration easier, so this is a harder test in that respect, and an easier one in others (no folding, one known frame).
  - One registration tool, with its default settings. A different flexibility could change the result either way.
  - The T1 view only.
  - No trained code: a component readout, as in stages 145 and 194.
- **Run and data.**
  - On the PC, CPU only. No ADNI data is used, and nothing leaves the PC.
  - Registrations, maps and the template go in this session's scratchpad (temporary). Files go under `causal/stage195/`.
- **Amendment A1, 13 Dec 00:19: each scan is blurred before registration.** Written after calibrating on known stretches only. No factor had been read from any stretch map, and no bank's maps had been made.
  - **What happened.**
    - The stand-in test's known-stretch check failed at first: a scan enlarged by 5% read +.177 against the true +.146.
    - Calibrating on more known stretches with the phantom's hard-edged scans showed the default registration doing nothing for 2% or −3%. That probe was flawed: nearest-neighbour scaling by 2% leaves every voxel within 25 of the centre unchanged.
    - A smooth (trilinear) probe blurred the moved scan but not the template, and every setting then overestimated enlargements.
    - Blurring the template and the probe equally (σ = 1 voxel, as real MRI is blurred by the scanner) fixed it. With its defaults, the registration recovered known uniform stretches accurately: +2% read +.058 against +.059, −1% −.036 against −.030, −2% −.066 against −.061, +5% +.156 against +.146. Stretches of +0.5% and +1% read at about half size (+.007, +.014), always with the right sign.
    - Extra smoothing inside the registration (`-smooR 1 -smooF 1`) lost the +0.5% and +1% stretches, so it is not used.
  - **What changes.**
    - The image registered is the scan plus 1 inside the brain (0 outside), Gaussian-blurred with σ = 1 voxel. This stands in for the scanner's point-spread function, which the phantom lacks.
    - The template is built from these blurred images. `reg_f3d` keeps its defaults.
    - A blurred scan takes about 2 s to register, so all five arms fit (about 30 minutes).
  - **Test:** the known-stretch check now registers a blurred scan to itself stretched by +2%, −2% and +5% (cubic resampling). Each mean log Jacobian inside the eroded brain must have the right sign and lie within .02 of the truth.
  - **Unchanged:** the arms, the readout, the checks, R195, the expectation and the limits. The hard-edge limit now reads: the phantom's hard edges are blurred to stand in for partial volume; how well that stands in for a real scanner is not tested.
- **Amendment A2, 13 Dec 00:40: an affine step before the nonlinear warp.** Written after the stand-in test failed in scoring, and before any factor was read from a full-size map. No full-size map had been made.
  - **What happened.**
    - In the stand-in (template from 32 scans, one round), about 15% of the stretch maps held non-finite voxels, up to about 5,000 in a map. Their log Jacobian was undefined because the warp had folded.
    - On six such scans, the warped scan correlated with the template at −.64 to .53: the registration had diverged, starting from rigid alignment against brains up to 15% larger or smaller.
    - With NiftyReg's affine `reg_aladin` (its defaults: affine with 12 parameters, symmetric) run first and passed to `reg_f3d` as its starting point, none of those scans or two others folded, and correlations rose to .87–.99. A log-Jacobian penalty (`-jl .01`) with the affine changed little, so it is not used.
  - **What changes.**
    - Every registration (template rounds and maps) is `reg_aladin` then `reg_f3d -aff`, both with their defaults.
    - The stretch map is the log of the full transformation's Jacobian determinant (affine times nonlinear, from `reg_jacobian -jac`), so brain size stays in it, as before.
    - Any determinant below .05 (a fold) is set to .05 before the log, and counted.
    - **New check:** in every arm, fewer than 0.1% of brain voxels (the template's mask, over all maps) are set this way. Otherwise the stage stops. It replaces the finite-maps check, which holds by construction now.
    - The known-stretch test runs through the same pipeline.
  - **Unchanged:** the arms, the readout, the brain-size check, R195, the expectation and the other limits. "No affine step" leaves the limits.
- **Built 13 Dec 00:55, before any full-size map or factor read.** Hashes: fdc897569088 stretch195.py; 4d4a7a8366b1 score195.py; 0f71faeb0bff test_stretch195.py; 089aabca8982 run195.sh.
  - `test_stretch195.py` passes (`test_stretch195.log`), with no ADNI data:
    - **Known stretches,** through the full pipeline (affine, then nonlinear): +2%, −2% and +5% read +.058, −.060 and +.141 against +.059, −.061 and +.146.
    - **End to end on stage 194's small stand-in banks:** a template from 32 scans in one round (median correlation .88 → .93, no voxel floored). Every arm is registered; at most 0.03% of brain voxels are floored. The scorer and its rules run.
    - The reads at n = 32 mean nothing (S0's brain size reads only .11 from C there). The brain-size check at full size decides whether the maps track the anatomy.
  - **Earlier runs:**
    - run 1: the nearest-neighbour known-stretch probe, before A1;
    - run 2: stopped by me when its workers were pinned to two CPUs;
    - run 3: failed in scoring on folded maps, before A2.
    - Their logs are `test_stretch195_run1.log` to `_run3.log`.
  - **CPU fix:** each registration is launched through `taskset` with the parent's CPU set. Forked workers were found on CPUs 0 and 8 only (cause unknown); where a registration runs does not change its result.

#### Reading, 13 Dec 04:43 (template 00:56–01:01; maps 01:01–04:40; scored 04:40–04:42; the rules above with amendments A1 and A2 are unchanged)

- **Checks passed:**
  - every map is finite in every crop;
  - floored (folded) voxels are at most 0.097% of brain voxels (S3; S0 0.036%, S1 0.019%; the limit is 0.1%);
  - **the warp tracks the anatomy:** in S0, brain size reads .91 raw from the stretch maps in C (needs .50).
- **Registration:**
  - the template's second round raised the median correlation from .84 to .97;
  - test scans against the template: .82 → .99 median in every clean arm, and .73 → .98 in S3;
  - the worst single scan per arm reached .47–.71 after the warp.
- **Redrawn test subjects:** 1 in each amplitude arm, 11 in S3.
- **R195: they do not.** In S1 (temporal and thickness edges moving at most 0.12 and 0.06 voxel), the stretch maps read temporal's own part at −.00 (raw .23) and thickness at .00 (raw .60 to .61). The intensities read −.00 and −.00 (stage 194).
- **Described:** own part from the stretch maps, against the intensities in the T1 view (stage 194):

  | Arm | temporal (T) | thickness (T / C) | ventricle (V) | burden (L) |
  |---|---|---|---|---|
  | S0 | .68 vs .72 | .46 / .34 vs .29 / .18 | .51 vs .30 | .31 vs .50 |
  | A = 1/4 | .35 vs .45 | .11 / .04 vs −.03 / −.01 | .48 vs .29 | .33 vs .50 |
  | A = 1/16 | .03 vs .00 | −.00 / −.02 vs −.00 / −.01 | .47 vs .29 | .29 vs .50 |
  | S1 | −.00 vs .00 | −.00 / .00 vs −.00 / −.00 | .50 vs .29 | .29 vs .50 |
  | S3 | −.00 vs −.00 | −.00 / −.00 vs −.01 / −.00 | .34 vs .27 | .05 vs .21 |

  - At full size, the stretch maps read more thickness (.46 against .29) and more ventricle (.51 against .30) than the intensities, and less burden (.31 against .50). Burden is a lesion's brightness, not a change of shape.
  - At A = 1/4 (edges moving 0.47 voxel for thickness, 0.94 for temporal), the stretch maps still read thickness's own part (.11) where the intensities read none (−.03). Temporal reads .35, against .45 in T1 (.25 in the lower view).
  - At A = 1/16 and 1/32 (a quarter to a tenth of a voxel), both readouts read nothing. At ADNI size, the stretch maps carry no more than the intensities.
  - S3 (ADNI-sized factors plus the nuisance fields): nothing for temporal and thickness; burden falls to .05.
- **Expectation:** "partly, temporal recovered and thickness not" was not met: neither was recovered. Thickness was the one the stretch maps helped at moderate size.
- **What it means.**
  - A nonlinear warp's stretch map measures shape changes the intensities miss once they reach about half a voxel: thickness at A = 1/4, and ventricle and thickness at full size.
  - It does not resolve changes of a quarter to a tenth of a voxel, the size estimated for ADNI's structure-specific anatomy. In the phantom, neither intensities nor stretch maps read them.
  - Two segmenters do agree on that anatomy on real ADNI scans (stage 191), so it is measurable in real images. But neither readout tested here gets it in the phantom.
- **Limits:** as written. The phantom's edges are artificially blurred hard edges with noise and no texture, so real MRI may be easier or harder to register. One registration tool, with its defaults plus an affine step.
- **What follows (from the rules):** "they do not": this registration cannot recover sub-voxel factors on the phantom, and ADNI would need a different route. Under the user's condition ("If this works run the ADNI run too"), stage 197 is not run. The next step goes to the user.
- **Results:** `score.json` (62477ca86f7f), `rules.txt` (71a67b4258a8), `logs/run195.log` (0244a0b7bcdc). The maps (about 8 GB) and stage 194's banks (about 22 GB) are in the session scratchpad.
