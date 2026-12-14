# Proposal: the contrastive code across time points (7 Dec 2026; brought up to date 8 and 10 Dec)

Status: a proposal for the user to accept, change or reject. Step 0 ran as stage 162 (read 10 Dec,
`causal/stage162/NOTES.md`); steps 1 and 2 are not built. The counts in section 3 were made on 7 Dec on the PC, from
the LONI download trees and the tables in `~/projects/siemens/data_adni/`; section 0's 10 Dec counts also use the
user's new tables. All counts here are aggregates. One subject list exists, outside the repo, with the user's OK
(section 0, 10 Dec).

## 0. What changed on 10 Dec: step 1's inputs are settled

- **The brain masks are FreeSurfer's SynthStrip 1.6, default settings, run on each BET output** (confirmed 10 Dec).
  - The files show it. All 3,567 masks were written on 17 Apr 2026 between 11:02 and 18:45, about 7.5 s per scan.
  - In every scan `_brain_stripped` was written about 0.1 s before `_brain_mask`, which is SynthStrip's `-o` then
    `-m`.
  - `_brain_stripped` is the BET output with everything outside the mask set to zero (40 of 40 scans).
  - Reproduced with `freesurfer/synthstrip:1.6` (Docker, the user's OK) on 8 random subjects' BET outputs, 16 scans:
    - 13 masks are identical voxel for voxel; 3 differ by one voxel in about 1.5 million;
    - all 16 `_brain_stripped` images, and their headers, are identical.
  - Command: `mri_synthstrip -i X_RAS_brain.nii.gz -o X_RAS_brain_stripped.nii.gz -m X_RAS_brain_mask.nii.gz`.
  - **The whole chain:** dcm2niix, RAS, `reg_aladin` rigid to MNI, FSL BET (`-f 0.5 -g 0`), then SynthStrip on BET's
    output.
  - **BET is reinstalled and reproduces the stored outputs exactly** (10 Dec, the user's OK).
    - FSL had gone from the PC. `skull_strip.sh` calls `~/fsl/bin/bet`, and `~/.profile` still sets
      `FSLDIR=/home/ng24/fsl`.
    - The BET outputs' header string `2501.4 2025-04-22T09:56:22+01:00` is `fsl-newimage` 2501.4. That library
      shipped in FSL 6.0.7.18 and 6.0.7.19.
    - The FSL lines in `~/.profile` date from 18 Dec 2025, when 6.0.7.19 was current (4 Nov 2025 to 4 Mar 2026).
    - Installed: 6.0.7.19's BET only, `fsl-bet2` 2111.9 (build `h3f28083_0`) and `fsl-newimage` 2501.4
      (`hb0b1025_1`), the builds that existed then. The other packages are at 6.0.7.19's versions.
    - It is a conda prefix at `~/fsl` (574 MB), so `skull_strip.sh` runs unchanged. The FSL channel is now
      `https://fsl.fmrib.ox.ac.uk/fsldownloads/fslconda/public/`.
    - On the same 16 scans (`-f 0.5 -g 0`, about 2 s each), all 16 outputs are identical to the stored `_brain` files,
      voxel for voxel and in every header field.
  - **A failure to keep in mind:** where BET's output was poor, SynthStrip's mask collapsed.
    - Example: one FLAIR among 40 random scans has 8,292 mask voxels, against about 1.5 million in a normal mask.
    - Over all 3,567 masks, 15 are under 1.0 million voxels (T1 4, FLAIR 11).
    - The bank's exclusion rule drops such pairs (T1/FLAIR mask Dice at least .9, each mask at least 300 mL). It
      applies to new visits unchanged.
- **The rest of the chain, checked on the same 16 scans (10 Dec, the user's OK): registration cannot be reproduced.**
  - The scripts are `dicom_to_nifti_multiprocessing.py`, `reorient_multiprocessing.py`, and `registration2.py` with
    `helpers.register_images`. nipype ran these commands:
    - `reg_aladin -aff A -flo RAS -nac -omp 1 -platf 1 -ref MNI -res OUT -rigOnly`;
    - then `reg_resample -flo RAS -inter 1 -omp 1 -ref MNI -trans A -res OUT`, which overwrites `OUT`.
    - MNI is `~/projects/mri_preproc/mni/icbm_avg_152_t1_tal_lin.nii`. The script's `~/mri_preproc` path has moved.
  - **dcm2niix gives identical data and orientation in all 16, but 8 of the names change.**
    - The stored files were made by 1.0.20211006, Ubuntu's package, installed 11 Nov 2025. It was upgraded to
      1.0.20240202 on 12 May 2026.
    - The new version keeps parentheses (`(MSV21)`).
    - On some GE ADNI4 FLAIRs it takes another protocol field (`ADNI4_GE_UHP_...`), which has no "FLAIR". The loader
      needs "FLAIR" in the name.
    - Use 1.0.20211006 for new visits.
  - **Reorientation** (nibabel `as_closest_canonical`) is identical where the stored file is the original. Two
    histories intervene:
    - The stored T1 `_RAS` files were rewritten on 17 Dec 2025 as float64, with small differences (max .006 to
      1.5). The T1s had already been registered in November.
    - Three FLAIRs were registered from November's conversion (`_501`, `_4`). December's re-conversion (`_501a`,
      `_4a`) later replaced their `_RAS` files.
  - **Registration.** The stored registrations ran on this PC's GPU (`-platf 1`), not on Run:ai.
    - The evidence: nipype's record of the last run (18 Dec 2025, 16:23) gives host `sie114-u-pc`, `reg_aladin` from
      `/usr/local/bin`, "Platform: cuda_platform" and 7 s.
    - File dates: T1s were registered on 19–20 Nov 2025, FLAIRs on 19–20 Nov and 17–18 Dec.
    - NiftyReg's CMake compiles only for the card it detects at configure time (`-gencode
      arch=compute_XX,code=sm_XX`, no PTX).
      - The 18 Nov 2025 build detected capability 7.5 (Turing), so the PC had a Turing card then.
      - It now has an RTX 3090 (`sm_86`), which cannot run that build ("no kernel image is available").
      - The PC has been up since mid-February 2026.
    - **Rebuilt for the 3090** (10 Dec): the same commit (`d7e15df`, 1.5.78) with the same settings.
      - Settings: `/usr/bin/cmake` 3.22.1, gcc 11.4, CUDA 12.4, Release; CUDA, OpenCL, OpenMP and SSE on.
      - Configure has to run twice: the second run adds the CUDA include path, as in the original build.
      - The binaries are in `~/projects/mri_preproc/niftyreg-build-sm86/reg-apps/`. Nothing is installed.
    - **GPU `reg_aladin` is not repeatable.**
      - Three runs on the same scan landed 0.6–4.9 mm apart. All 4 scans tried gave a different transform each run.
      - On one FLAIR, every GPU run was 15–19 mm from the CPU result.
      - So no card, the original included, reproduces the stored registrations exactly.
    - **CPU `reg_aladin`** (`-platf 0`, otherwise the same command) is repeatable: identical in 4 of 4. On the same
      inputs:
      - it lands 0.3–2.5 mm from the stored transforms, as the largest displacement over a brain-sized box;
      - its images correlate .955–.999 with the stored ones;
      - its mutual information with the MNI template matches the stored registrations' to within .001 (16 of 16).
        The new GPU runs are mostly lower.
  - **So both visits should be preprocessed the same way, now, with the CPU path.**
    - Re-register visit 1 of the longitudinal subjects with the CPU path, and re-encode it. Do not pair the stored
      GPU-registered visit 1 with a CPU-registered visit 2.
    - The same scan registered both ways also gives a real-data reference: how much registration alone moves the
      code.
    - The user agreed on 10 Dec ("Yes, both").
- **Preprocessing (started 10 Dec): `longitudinal_preproc.py`** (this folder).
  - `manifest` writes `/data/natalia/longitudinal/manifest.csv`, outside the repo.
    - Visit 2: 838 sessions (close 386, progression 74, stable 378). Every downloaded candidate series is included.
    - Visit 1: the bank's own T1 and FLAIR for the same 662 subjects, reconverted from their raw DICOMs.
  - `run` runs the stored chain for both visits:
    - dcm2niix 1.0.20211006, extracted from Ubuntu's package to `~/projects/mri_preproc/dcm2niix-1.0.20211006`;
    - RAS;
    - CPU `reg_aladin -rigOnly`, then `reg_resample`, with the affine kept per view;
    - BET `-f 0.5 -g 0`;
    - SynthStrip 1.6 on BET's output.
  - Layout: `/data/natalia/longitudinal/<visit1|visit2>/<stage>/<key>/<t1|t2>/<image>/`. The key is the subject for
    visit 1 and `subject__YYYYMMDD` for visit 2.
  - File names follow the stored files' style: the IDA series description, then the series number.
    - That is not dcm2niix's own name: this build keeps parentheses and names GE series after the study protocol, so
      the stored names must have been tidied after conversion.
  - Checked on 4 subjects (8 visit-1 views):
    - conversion gives data identical to the stored NIfTIs in 8 of 8;
    - CPU registration correlates .966–.998 with the stored GPU registrations;
    - masks overlap the stored ones at Dice .981–.991.
  - Rule set before results, for repeated scans (1 T1 and 9 FLAIR sessions): keep the candidates that pass the bank's
    exclusion rule (mask ≥ 300 mL; T1/FLAIR mask Dice ≥ 0.9); if several pass, take the highest image ID (the later
    acquisition).
  - **Done 11 Dec (about 22 h, slowed by other jobs sharing the CPUs).** Every stage ran for all 3,010 rows except one
    visit-2 session. The scanner header puts that head about 21 cm above the template, so `reg_aladin -nac` found no
    block matches for either view. It is dropped rather than registered differently.
  - `select` writes `/data/natalia/longitudinal/selected.csv`. It puts every T1/FLAIR pair through the bank's rule and,
    in each session, keeps the passing pair with the highest image IDs.
    - Visit 1: 645 of 662 kept, 17 excluded.
    - Visit 2: 809 of 838 kept (all 10 repeat sessions had 2 passing pairs), 28 excluded, 1 failed registration.
    - Usable, meaning both visits kept: 797 sessions, 635 subjects (close 363, progression 69, stable 365).
    - One T1 was split by dcm2niix into the standard image and a Philips M_FFE copy (same geometry, same mask
      volume). The file without the letter suffix is used.
  - New visit-1 masks vs the stored masks: median T1/FLAIR Dice .965 for both; 17 below .9 now, 23 before.
    - 13 subjects fail both; 10 failed only the stored masks (several at Dice .01–.38, stored registration failures).
    - 4 fail only the new masks: 3 borderline (.877–.897) and one CPU registration that went wrong (.539).
    - Both visits use the new masks, so they share one pipeline.
- **The user's tables replace the IDA image list** (10 Dec, in `new_data_2/`; git-ignored as `*.csv`).
  - `MRI3META` lists every 3T MRI session: 9,844 rows, 2,836 people. `MMCONDCT` says whether the scan was done.
  - `UCD_WMH` lists FLAIR images, with image ID and 2D or 3D. ADNI3/4 FLAIRs are 3D; ADNI GO/2 FLAIRs are 2D.
  - Also in the folder: DTI ROI means, medical history, modified Hachinski, amyloid PET (UC Berkeley 6 mm) and vitals.
  - Every bank image is 3T: the DICOM headers of all 1,795 T1 and 1,783 FLAIR series read 3.0 T.
- **Counts** (aggregates):
  - The base is the 1,545 PC subjects whose T1 and FLAIR are within 30 days of each other. The bank keeps most of
    them.
  - 855 have another ADNI3/ADNI4 session at least 60 days from the bank's scan, 1,885 such sessions in all.
  - **(a) close** (within 18 months; median 1.1 years): 470 subjects, 462 with a 3D FLAIR at that visit.
  - **(b) progression** (at least 2 years, the later diagnosis more advanced; median 3.1 years): 95 subjects.
    - CN → MCI 44, MCI → AD 49, CN → AD 2.
    - 77 have a 3D FLAIR.
  - **(c) stable** (same diagnosis, at least 2 years, the visit nearest the progressors' median interval): 418.
    - CN 284, MCI 108, AD 26.
    - 376 have a 3D FLAIR.
  - Together: 983 sessions, 915 with both views; 916 are ADNI3/4.
  - "3D FLAIR" includes ADNI3/4 sessions not yet in `UCD_WMH` (169, 7 and 44 of the three).
  - The 7 Dec count had 148 progressors. It also took subjects whose two views are years apart, and 1.5 T visits.
- **The download list is image IDs** (the user asked on 10 Dec, when the subject search returned about 13,000
  scans). The lists are in `/data/natalia/longitudinal/`, outside the repo. Each is comma-separated plain numbers, in
  lines of up to 200.
  - `ida_image_ids_all.txt`: 1,690 IDs, the full list. Use this one.
  - `ida_image_ids_added.txt`: the 277 IDs not in the first list, for a download already started from it.
  - `ida_image_ids.txt`: the first list (1,414 IDs, from the tables only). One of its IDs is no longer needed.
  - `longitudinal_ida_ids.py` (this folder) writes the first two with `--write`, from:
    - the tables;
    - the user's IDA search export of 10 Dec (13,499 series of 845 subjects), left at its upload path and not copied.
  - Picks (rules a–c, ADNI3/4 visits only): close 464, progression 77, stable 396.
    - The stable visits are nearest the progressors' median interval, 3.03 years.
  - Where the image IDs come from:
    - The tables: T1 from UCSFFSX7, FLAIR from UCD_WMH, the row within 30 days.
    - Otherwise, the export: the series on its nearest study date within 30 days.
    - Check at visit 1: the tables' IDs equal the downloaded original series' IDs for 1,409 of 1,425 FLAIRs and 1,372
      of 1,509 T1s.
    - Check against the export: 690 of 691 table T1 IDs, and all 706 table FLAIR IDs, are that session's series in it.
  - How series are chosen from the export:
    - `_ND`, `ORIG`, `_MPR_` reformats and `VWIP` are left out.
    - The standard T1 is preferred over the CS/HS one; the tables did the same in 17 of 17 sessions.
    - Where a scan was repeated, every candidate is kept, to be chosen after download (1 T1 and 9 FLAIR sessions).
  - **Rule added 10 Dec: a pick must have a T1 and a FLAIR in IDA.**
    - The group (close, progression, stable) is still decided from every session.
    - Where the first choice has no T1 or no FLAIR, the pick moves to the next session that meets the same rule (13
      picks).
    - Where no session qualifies, the pick is dropped (97).
  - **Result: 840 sessions with both views**: close 387, progression 74, stable 379; ADNI3 617, ADNI4 223.
  - Why 97 picks are dropped:
    - 44 ADNI4 visits have a FLAIR in IDA but no T1 yet; 36 of them are from July 2026 or later.
      - ADNI4 T1s reach IDA months after the FLAIRs.
      - In the export, 20% of the July–November 2026 sessions have a T1, against 91–100% of earlier ones.
      - A later export may recover these visits.
    - 27 ADNI4 visits have no images in IDA yet (19 of them from 2026).
    - 23 ADNI3 visits from 2017–2023 are in MRI3META but have no series in IDA within 30 days; perhaps they failed
      QC.
    - 2 ADNI3 visits lack a T1, and 1 lacks a FLAIR.
  - Size: about 77 GB.
    - That is about 91 MB per session (T1 47, FLAIR 44), at the median of the PC's downloads.
    - `/data` had 333 GB free on 10 Dec. Convert and drop the DICOMs batch by batch.
  - The subject list below is superseded:
- **The first download list** (the user's OK, 10 Dec): `/data/natalia/longitudinal/ida_subjects.txt`, outside the repo.
  - It holds the 855 subject IDs, comma-separated, in six lines of up to 150 (one IDA search each).
  - In IDA's Advanced Search: ADNI, phases ADNI3 and ADNI4, these subject IDs, MRI, original images.
  - Keep the MPRAGE and FLAIR series. Leave out `_ND`, MUSE segmentations and localisers.
  - Size: about 91 MB per session at the median of the PC's downloads (T1 47, FLAIR 44), so about 170 GB for all 1,885
    sessions. `/data` had 333 GB free on 10 Dec. Convert and drop the DICOMs batch by batch.

## 0b. What changed on 8 Dec

- **ADNI's default resolution is now 2 mm** (the user, 8 Dec: "we need to by default work on 1mm or 2mm only").
  - Steps 1 and 2 now use the 2 mm bank (`bank_n4_96`), stage 131's 2 mm codes and stage 144's 2 mm autoencoder.
  - 3 mm codes are described as references. 1 mm joins only if stage 157 produces models.
- **Step 0's renderer question is settled** (a pipeline probe on 8 Dec; it read no code):
  - `render_pseudo_mri` plus `normalize_views` re-render a stored test subject of `bank_causal_nofield_fixedpos`
    from its latents to within one float16 step (3 of 3 subjects; about 0.1 s each).
  - Anatomy and style already come from separate inputs, so no patch to the latent draw is needed.
  - The renderer has no head-position latent. A synthetic re-scan therefore differs only in gain, bias, noise level
    and the noise draw (the bank has no bias field). It is an easier zero than a real re-scan.
  - Burden moves the lesion. ±1 SD changes its volume by about −50% / +30%, and it saturates near 128 voxels.
  - Some moves leave no room for the lesion. Over 40 subjects × 2 directions at ±1 SD, this happened for brain 2,
    ventricle 1, lr 1, and none of the others.
- **Step 0 is worked out below, with draft rules (section 4).**
- **What each step must add to existing code** is listed (sections 4 and 4.1). This includes four tool options and a
  chart refit.
- **Step 1's preprocessing chain is confirmed from the scripts** (`~/projects/mri_preproc/ADNI-preproc/scripts_preproc`).
  One gap remains: the brain masks' source (section 4.1). Settled 10 Dec (section 0).

## 1. In short

- **The question as asked** (one person: a scan close in time, then a scan years later with a new diagnosis) asks the
  right two things, but one person cannot answer them.
  - Nothing says how far the code moves between two scans of a brain that has not changed.
  - Over years, disease, ageing and scanner changes move the code together.
- **Recommended: the same two comparisons on every subject who has them, each against a reference with a known
  answer.**
  - Close visit: does the code still find the person (from the other modality, a year later) nearly as well as at
    one visit? Known answer: yes, because anatomy barely changes in a year.
  - Far visit with a new diagnosis: does the code move further, and along the disease direction, than in people with
    the same diagnosis followed for as long?
  - The single person is then the figure: picked by a rule, drawn against both references.
- **First, the same test on the synthetic bank, where the change is known.** No training; one to two days.
  - It ties the longitudinal use to the paper. A code that lost a factor's own part still reads the factor's value
    through its causes, so it looks complete at one time point.
  - Such a code should miss that factor's change, and report a false change when the factor's causes move.
  - A complete code, and the method's chart, should see every change.
- **Training with time points as the two views is a different method, not a run of this one.** The theorem says the
  code keeps only what both views share. Pairing a scan with a far scan therefore teaches the code to ignore the
  disease change. That is useful only as half of a two-code design (section 5), and it belongs after the deadline.

## 2. What each pairing teaches the code

Terms used below:

- **Trait:** anatomy that does not change over the interval (head size, folding pattern, asymmetry).
- **State:** anatomy that does change (ventricles, hippocampus, cortical thickness, white-matter lesions).
- **Contrast:** how a modality renders tissue.
- **Session:** the scanner, protocol, head position and noise of one acquisition.

| positive pair | what both views carry | what the code keeps (theorem) | what it drops |
|---|---|---|---|
| T1 and FLAIR at one visit (the current model) | trait, state, a little session (stage 106: no shared direction is more than 8% scanner) | trait and state | contrast |
| T1 at one visit, FLAIR at another years later | trait; the site, if both visits used one scanner | trait | the change in state; contrast |
| T1 at one visit, T1 at another | trait, most of the state, T1 contrast, often the same scanner and protocol | anatomy plus a protocol fingerprint | little; not recommended |

- The theorem is Yao et al.'s block identifiability: at the loss's optimum, a code as wide as the shared content is a
  one-to-one function of what both views share, and of nothing else.
- **So the current model's code should move with the state and stay put otherwise.** Those are the known answers that
  the two ADNI comparisons in section 4 test.
- InfoNCE at temperature .1 does not force exact alignment. So in a cross-visit code, the part of the state that
  barely moved over the interval can stay; the shorter the interval, the more stays. The interval is a dial, and the
  synthetic bank can measure it.
- **The current ADNI codes already saw some cross-visit pairs.** 137 of the 1,552 kept bank subjects (9%) have T1 and
  FLAIR more than a year apart (stage 106). The recipe was therefore taught a little time invariance. A retrain on
  same-visit pairs only is the clean version, and the control arm in section 5.

## 3. Data on hand (counted 7 Dec; aggregates only)

- **The PC's downloads hold one visit per subject.**
  - `/data/natalia/ADNI`: 1,791 subjects have T1 at exactly one date. `/data/natalia/ADNI_FLAIR/ADNI`: 1,783 have
    FLAIR at exactly one date. Two subjects have two T1 series from one day.
  - Every other time point has to come from LONI.
  - Diagnosis at the downloaded scan (DXSUM, the visit nearest the scan within 180 days): CN 945, MCI 627, AD 184;
    35 have none.
- **FreeSurfer's table (UCSFFSX7) shows which other visits have a usable T1 on LONI.** Counted over the 1,791
  downloaded subjects (the bank kept 1,552 of them), as visits more than 60 days from the bank's scan whose QC did not
  fail:
  - 874 subjects have at least one; 234 have six or more. Of the 3,442 such T1s, 467 are 1.5 T.
  - **Close:** 491 subjects have another visit within 18 months; 427 have the same diagnosis at both.
  - **Far, with progression** (at least 2 years apart, the later diagnosis more advanced): 148 subjects.
    - CN → MCI 70, MCI → AD 64, CN → AD 14.
    - The farthest such visit is 6.0 years away at the median (interquartile range 3.8–7.9).
    - That visit is in ADNI3 or ADNI4 for 107 subjects and in ADNI1, GO or 2 for 41.
  - **Far, same diagnosis (the controls):** CN 365, MCI 150, AD 28.
  - **Reversion only** (for example MCI → CN): 57.
  - About 28% of bank subjects are held out (validation plus test), so roughly 40 of the progressors are held out.
- **FLAIR at the other visit is not in the PC's tables.** On 10 Dec the user's `UCD_WMH` table added it (section 0).
  - ADNI3 and ADNI4 visits normally have a 3D sagittal FLAIR like the bank's.
  - ADNI GO and 2 had a 2D axial FLAIR, and ADNI1 had none. Those visits get a T1 code only; the model's two
    backbones are separate, so a T1 alone gives a code.
- **The LONI image list gives exact counts per view before anything is downloaded.** It is an export of IDA's advanced
  search as CSV (subject, visit, series description, date, image ID). Get it first. Superseded on 10 Dec: the user's
  tables were enough (section 0).

## 4. The recommended plan

### Step 0: the synthetic version, where the change is known (PC; no ADNI, no training; 1–2 days)

**The second visit.** Visit 2 is rendered for the 1,000 test subjects of the main bank (`bank_causal_nofield_fixedpos`;
t1_04, causal, field off, gain on, lesion fixed), through `bank.py`'s patches and the training split's fixed reference.
Each arm is a bank folder of its own, holding test arrays only. The main bank's other arrays are linked in, as
`residual_bank.py --source` links them.

| arm | factors at visit 2 | style and noise | role |
|---|---|---|---|
| R, re-scan | unchanged | new for each view | the known zero |
| I, own-part change | each of the seven factors moved by its own δ; parents and children left as they were | new | the main read |
| P, propagated | the same δ added to each factor's own noise and passed down the SCM | new | described |

- **δ.** For each factor k, δ_k ~ N(0, (0.5 SD_k)²), truncated at ±1 SD_k. SD_k is the factor's SD over the training
  subjects. The draws are independent across factors and subjects.
- **Seeds.** The new style (z_style for each view), the noise seed and δ come from per-subject streams seeded outside
  every subject's own seed range (checked in code).
- **Why arm I moves every factor at once:** one render per subject serves all seven readouts. Because the δs are
  independent, each factor's change is read cleanly.
  - In arm I, a factor's value changes only by its own δ. A factor's own part is what the SCM adds beyond its parents,
    so in arm I a factor's change is a change of its own part only.
  - That is exactly what a code that lost the own part cannot see.
- **Dropped subjects.** A subject whose visit 2 leaves no room for the lesion is dropped from that arm. The count is
  reported, and the stage stops if more than 3% of subjects are dropped.
- **Residuals** come from the main bank's population mask, PCA basis and scale. Nothing is refitted on visit 2.
  - This needs a new option, `residual_bank.py --frozen-from BANK`.
  - The scale is not stored. It is recomputed deterministically from the main bank's training images, as now.

**Representations** (existing checkpoints on the PC; nothing is trained):

- C10: stage 97's 10-unit codes (seeds 66–75) and their 7-unit charts.
  - Charts are saved as codes, not as functions. Each chart is refitted with `chart_check.py`'s own seed and inputs.
  - Check first: each refit must reproduce the saved test codes (correlation at least .999 per unit). Otherwise the
    chart arm stops.
- M8: the 8-unit codes trained directly.
  - Stage 95's codes, which stage 96 read non-linearly.
  - Stage 100's reference arm (seeds 6–15; 5 of 10 hold by the linear rule).
  - They include complete codes and codes that lost an own part.
- AE: stage 123's 8- and 10-unit autoencoders (seeds 6–15 and 66–75).
- The untrained twin of each architecture, as the floor (`causal_bundle.py --untrained`'s calibration).

**Labels fixed before any visit-2 code is read.** Each code's per-factor readings at visit 1:

- the non-linear own-part R², from stage 96's readout (`causal/stage96/nonlinear_complete.py`);
- the raw-value kernel R².

Stage 96 already has them for some codes. The others (stage 97's codes, stage 100's arm, the autoencoders) are read
with the same script on visit-1 test codes first. From these readings:

- **Complete:** stage 96's verdict (both measures at least .40 in both views).
- **A silent loss of factor k** (per code and view): k's own part reads under .40 while its raw value reads at least
  .60. The code looks complete at one time point.

**Readouts.**

- **The change seen.**
  - f_k is a kernel ridge readout from one view's code to factor k's value. It is fitted on the main bank's 2,000
    training subjects (penalty and bandwidth by 5-fold cross-validation on them).
  - It is then applied unchanged to the test subjects at both visits: Δ̂_k = f_k(visit 2) − f_k(visit 1).
  - R²_change(k) is the squared correlation of Δ̂_k with δ_k over arm I's subjects. Nothing is fitted on test
    subjects.
  - Read within each view (T1 to T1, FLAIR to FLAIR). Across views (T1 at visit 2 against FLAIR at visit 1) is
    described.
  - This is how a user would read the code over time: one cross-sectional readout, applied at both visits.
- **The zero (arm R):**
  - re-identification among the 1,000 subjects: top-1 from visit 2 to visit 1, within view and across views, against
    the same-visit cross-view top-1;
  - per factor: the SD of f_k's re-scan difference against the between-subject SD.
- **Described:**
  - the false change: Δ̂_k regressed on the other factors' δ. Expected: a code with a silent loss of burden reports a
    burden change when the ventricles move;
  - the slope of Δ̂_k on δ_k;
  - a direct kernel R² of δ_k from both visits' codes (5-fold within the 1,000);
  - arm P;
  - results by size of change (|δ| under and over .25 SD);
  - subjects whose lesion sits near the 128-voxel cap.

**Draft rules** (to go into HANDOFF section 6 before anything runs; thresholds open to the user):

- **L0, the gate: the re-render is right.**
  - In the synthetic bank, a re-scan and the other view at the same visit are statistically the same thing: the same
    anatomy, with independent style and noise.
  - So for every trained code, cross-view top-1 across the re-scan must be within .03 of the same-visit cross-view
    top-1.
  - If not, the replay is wrong. The stage stops and nothing else is read.
- **L1, complete codes see every change.**
  - Applies to the codes and charts that are complete by stage 96's reading.
  - Works if at least 80% of them reach R²_change of at least .30 for every factor in both views. Fails at 60% or
    fewer.
- **L2, the diagnosis over time.**
  - In each silent loss of factor k, R²_change(k) is under .15.
  - Works if that holds in at least 80% of silent losses, and if the same factors reach .30 in at least 80% of
    complete codes. Fails if it holds in under 50% of silent losses.
  - Unresolved, and described, with fewer than 5 silent losses.
- **L3, the own part predicts the change; the raw value does not.**
  - Over trained codes × factors × views, take two Spearman correlations: R²_change with the own-part R², and
    R²_change with the raw R².
  - Works if the first exceeds the second by at least .20, with the 95% interval (bootstrap over codes) above 0.
  - Fails if the difference is 0 or less.
- **Expectation** (confidence moderate):
  - L0 holds.
  - L1 works.
  - L2 works if there are enough silent losses. Burden is the likely one, since it reads .73 from its causes alone
    (HANDOFF section 3).
  - L3 works.
  - The autoencoders sit below the complete contrastive codes on burden's change (stage 123: they miss burden's own
    part).
- **What follows if L2 and L3 work:** the paper's diagnosis has a downstream cost that one time point cannot show.
  A code that reads a factor well can still miss every change in it. That fits the paper as one figure: R²_change
  against own-part R², one point per code and factor.
- **Cost:**
  - rendering, about 3 × 1,000 subjects at 0.1–0.2 s each;
  - residuals in minutes;
  - encoding about 60 code checkpoints × 3 arms on the 3090, minutes each;
  - kernel readouts on the CPUs, one report at a time.
  - Building and tests take a day. Under the per-subject rule nothing here is ADNI, so it all stays on the PC.

### 4.1 Step 1: ADNI's other visits (the user's LONI download, then the PC; about a week elapsed)

- **The image list is no longer needed** (10 Dec, section 0). The user's `MRI3META` and `UCD_WMH` tables give the
  sessions and the FLAIR type. The subject list for IDA is written. The user downloads every ADNI3/4 T1 and FLAIR of
  those subjects, and the selection runs on the downloaded trees.
- **Selection on the PC** (a new `longitudinal_select.py`).
  - It reads the downloaded trees (dates and image IDs from the folder names), `MRI3META`, UCSFFSX7 and DXSUM, and no
    code or split.
  - It writes the image IDs for a LONI collection, plus aggregate counts per rule.
  - This is the same kind of PC-side table as stage 105's `adni_anchors.py table`.
- **What to select, for the bank's subjects:** T1 and FLAIR at
  - (a) the nearest other visit within 18 months;
  - (b) the first visit at least 2 years away with a more advanced diagnosis;
  - (c) for stable subjects, the visit nearest a matched interval;
  - (d) any same-day repeat T1 the list shows: the real-data zero.
  - Leave out `_ND` series (the same acquisition reconstructed without distortion correction, not a repeat), MUSE
    segmentations and localisers.
  - Upper bound on sessions, from section 3: about 1,200 subjects' worth, with overlap; the list gives the exact
    count.
- **Preprocess exactly as the bank was** (confirmed 8 Dec from `~/projects/mri_preproc/ADNI-preproc/scripts_preproc`):
  - dcm2niix (`dicom_to_nifti*.py`), then RAS (`reorient*.py`).
  - Then NiftyReg `reg_aladin`, rigid only (`rig_only_flag`, `nac_flag`), to `icbm_avg_152_t1_tal_lin.nii`, with
    linear resampling (`registration2.py`, `helpers.register_images`). Each modality is registered to MNI on its own.
  - `reg_aladin` and `dcm2niix` are installed on the PC.
- **Brain masks: SynthStrip 1.6, default settings, run on BET's output** (confirmed 10 Dec, section 0).
  - The bank reads `/data/natalia/ADNI_stripped_masks/<subject>/{t1,t2}/*_brain_mask.nii.gz` (dated 17 Apr 2026).
  - BET (`skull_strip.sh`: `-f 0.5 -g 0`, writes `_brain`) was reinstalled on 10 Dec. It reproduces the stored
    outputs exactly on the same 16 scans (section 0).
- **The bank at 2 mm** (`adni_bank.py --spacing 2 --res 96`, as `bank_n4_96`): N4, block means, box, z-score and the
  exclusion rule, unchanged.
  - **New option `--split-from MANIFEST`.** The builder recomputes the split from the subject set. A visit-2 bank holds
    a different set, so its split would change. Each subject must keep its original split, and new subjects are
    refused.
  - The manifest records each row's visit date and image ID. It is per-subject, so it stays on the cluster.
  - A 3 mm bank of the same scans is cheap (same preprocessing), for the references. A 1 mm bank joins only if stage
    157 produces models.
- **Fit nothing on the new scans.**
  - Residuals come from `residual_bank.py --frozen-from bank_n4_96`: the original bank's mask, basis and scale (the
    same option as step 0).
  - The gauge is stage 73's, recomputed on the original training images. This needs
    `adni_width.py export --encode-bank OTHER`.
  - The 2 mm autoencoder (stage 144, stage 120's trainer) needs the same "encode another bank" path.
- **Where.** Preprocessing on the PC (the raw data and NiftyReg are here). The bank, codes and IDs live on the
  cluster, under the per-subject rule (HANDOFF section 2); only aggregates come back.

### 4.2 Step 2: ADNI readouts (no training; one CPU job on the cluster)

- **Representations, at 2 mm** (the default since 8 Dec):
  - stage 131's three 2 mm codes (20 units; seeds 42, 1, 2), and the pick among them by the cross-seed score;
  - the pick's chart at the label-free width, charted at 2 mm as stage 90 charted at 3 mm;
  - stage 144's 2 mm autoencoder;
  - each one's untrained twin;
  - the 2 mm image's 64 PCA scores.
  - Described as references: the 3 mm pick (seed 42) and its 14-unit chart, the 64-unit code, and the 3 mm
    autoencoders (stage 120).
- **Q1: the close visit.**
  - Subjects: held out; both views from one visit at baseline (stage 106's definition); another visit within 18
    months with the same diagnosis; ADNI3 or ADNI4 at both.
  - Re-identification: from each subject's visit-2 code, find their visit-1 code among all these subjects' visit-1
    codes (top-1 and median rank). Across modality (T1 at visit 2 to FLAIR at visit 1, and the reverse) and within it.
  - Reference: the same code's top-1 at one visit (T1 to FLAIR at visit 1), over the same candidates.
  - Per shared direction (stage 106's CCA, fitted on training subjects): the intraclass correlation between visits.
  - Draft rule:
    - works if, for the pick and its chart, cross-visit cross-modal top-1 is at least 90% of the same-visit top-1,
      in both directions;
    - fails if it is below 70% in either;
    - otherwise unresolved. Twin, autoencoder and PCA are described.
  - Already known: in stage 106's A3, the first five shared directions kept their agreement to within .02–.04 in 34
    held-out subjects whose two views were more than a year apart.
  - Unlike the synthetic re-scan, a real visit adds repositioning, interpolation and true change. So Q1's reference is
    the same-visit top-1, not equality.
- **Q2: the far visit with a new diagnosis.**
  - Groups: progressors against stable subjects with the same first diagnosis, matched on
    - interval (± 1 year), age (± 3 years) and phase pair;
    - split: a scan the encoder trained on and a scan it never saw can differ in code for that reason alone.
  - Reversions are a negative control.
  - The code's change between visits: its size, and its projection on a disease direction fitted on other subjects'
    visit-1 codes (cross-fitted folds; AD against CN, and FreeSurfer's atrophy composite).
  - The change in anatomy: how much of FreeSurfer's change in stage 105's anchors (ventricle, hippocampus, thickness,
    wmh; UCSFFSX7 at both visits) the code's change predicts. Kernel R², cross-fitted, against the twin and the
    autoencoder. Copying UCSFFSX7 to the cluster needs the user's OK, as for stage 146.
  - Draft rule:
    - works if the projection separates MCI → AD from matched stable MCI with AUC at least .70, and at least .10
      above the twin;
    - fails if the AUC is under .60;
    - otherwise unresolved.
    - CN → MCI is described (less atrophy expected). Reversions should sit with the stable subjects.
  - Primary set: ADNI3 or ADNI4 at both visits (both views, one protocol generation). Pairs that reach back to ADNI1,
    GO or 2, or to 1.5 T, are described. Stage 106 found the codes read protocol era a little (.58–.63 against .5).
  - Step 0's L2 suggests an ADNI counterpart, described:
    - read each FreeSurfer anchor's change from the code, through a readout fitted at visit 1;
    - compare with the anchor's own part (stage 139's own parts of FreeSurfer's measures).
- **Q3: the single person.**
  - Picked by a rule before any code is read. For example: the held-out MCI → AD progressor, ADNI3 or ADNI4 at both
    visits, whose interval is nearest the group's median.
  - Drawn as their code's change against two bands: the close-visit band (Q1) and the matched-stable band (Q2).
  - A per-subject figure leaves the cluster only with the user's OK.
  - A one-person preview could run a day after downloading that person's visits. Without the bands it cannot be
    read.

## 5. The other framework: time as a view (a follow-up, after the deadline)

- **Design.** Two codes, trained on the subjects with both views at two ADNI3 or ADNI4 visits:
  - A: the recipe on same-visit pairs only (the clean version of the current model). It holds trait and state.
  - B: the same recipe on cross-visit cross-modal pairs (T1 at one visit, FLAIR at another at least 2 years away).
    It holds the trait.
  - The state is what A holds that B cannot predict: A's own part given B, read as own parts are read now.
- **Predictions.**
  - B re-identifies people across years at least as well as A. It reads head size and asymmetry, but not diagnosis or
    atrophy change.
  - The state carries Q2's progression signal and FreeSurfer's change, with less of the person's fingerprint than A.
- **Synthetic first.**
  - Step 0's arms give a bank with two visits per subject. The trait factors (brain, lr) never change; the state
    factors do. Step 0's renderer path already does this.
  - Does B keep only the trait (|C| = 2, plus what barely moves)? Does the state read as A's own part? How does what
    B keeps change with the interval?
- **Theory.** Yao et al.'s theorem identifies each pairing's shared block. The state is not a block that any pair of
  views shares. So it is identified only as an own part: up to a reparametrisation that may depend on the trait.
  Writing that statement down is a theory item.
- **Cost.**
  - A longitudinal bank with both views at two visits (count it from the image list).
  - Two arms at a few seeds on Run:ai, about 2 hours per 20,000-step run at 3 mm; more at 2 mm.
  - Fewer cross-visit pairs than same-visit pairs.
- **Related work to read first.**
  - von Kügelgen et al., NeurIPS 2021: augmentations isolate content (what the views share) from style.
  - Yao et al., ICLR 2024: multiview causal representation learning with partial observability.
  - Daunhawer et al., ICLR 2023: identifiability for multimodal contrastive learning.
  - Hyvärinen and Morioka, NeurIPS 2016 and AISTATS 2017: time-contrastive and permutation-contrastive learning.
  - Klindt et al., ICLR 2021: identifiability from sparse, slow temporal transitions.
  - Zhao et al., Medical Image Analysis 2021 (longitudinal self-supervised learning), and Ouyang et al., MICCAI 2021
    (longitudinal neighbourhood embedding): progression directions learned from brain MRI pairs.

## 6. Pitfalls

- Over years, disease, ageing and protocol change move together. The matched stable group and the phase-pair
  restriction are what separate them; one person cannot.
- Diagnosis is a noisy label of structure. Reversions are common (57 here), and CN → MCI can come with little atrophy.
  MCI → AD is the cleanest contrast.
- `_ND` series are not repeats. Any refit on the new scans (mask, residual basis or scale, gauge) puts their
  statistics into the code.
- The encoder trained on the training subjects' visit-1 scans. Re-identification is read on held-out subjects;
  progression is matched on split.
- 1.5 T visits and 2D FLAIR are a different domain: described, not ruled.
- The synthetic re-scan has no repositioning, so step 0's zero is cleaner than any real one. Step 0 says what a code
  can see in principle. Step 2 says what survives real acquisitions.
- Arm I moves factors independently, which real ageing does not. Arm P (along the SCM) is the realistic one, and it is
  described. L2 is ruled on arm I because only there is a factor's change purely its own part.

## 7. Timeline against ICML (abstract 14 Jan, paper 22 Jan) and the decisions

| step | who | elapsed | for the paper? |
|---|---|---|---|
| 0, synthetic | an agent on the PC | rules and build 1 day, run and read half a day | yes, if L2 and L3 work: what a lost own part costs over time |
| 1, image list, download, preprocessing | the user (LONI), then the PC | about a week after the list | no |
| 2, ADNI readouts | one cluster CPU job | a day after step 1 | Q1 and Q2 fit the ADNI transfer-and-limits section if read by early January |
| 5, trait and state | Run:ai training | weeks | no; a follow-up |

Decisions for the user:

1. Step 0: write rules L0–L3 into HANDOFF section 6 as stage 162 (or the next free number), then build and run it on
   the PC? The thresholds above are drafts.
2. Step 1's image list: settled 10 Dec. The user's tables replace it, and the IDA subject list is written (section
   0). Next is the user's download.
3. The brain masks: settled 10 Dec. They are SynthStrip 1.6 on BET's output, reproduced on 16 scans (section 0).
4. Time as a view (section 5) stays a follow-up after 22 Jan, unless you say otherwise.
