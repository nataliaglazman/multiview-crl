# Stage 211: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 211: on ADNI, does 3DINO-ViT, pretrained without labels on about 100,000 3D scans, read the medial temporal and deep grey own parts that our codes miss, better than the same network with random weights and better than the T1 intensities? (no training; one GPU job; rules written 14 Dec 16:03, before any of its code and before any result; the user asked to develop "start from a public pretrained 3D brain model", then said "let's just start with 3dino; this already exists on my PC i believe")

- **Why.**
  - Every model we trained reads the medial temporal (MTL) and deep grey (DGM) own parts at or near zero: the
    contrastive and autoencoder codes, 2 mm and 1 mm, pooled and dense (stages 144, 179, 190, 207–209). Stage 199
    trains the same network on the answers (run 3 still running).
  - The anatomy is real (a second segmenter agrees with FreeSurfer at .32 and .51, stage 191). The plainest
    explanation for the misses is too few scans: about 1,500, where brain-MRI self-supervision that keeps fine
    anatomy trains on about 10^4 or more (HANDOFF_log 14 Dec 08:09).
  - A public model trained on far more scans tests that explanation without training anything. If it reads these
    parts, scale is what our models lack; if it does not, more data alone would not help either.
  - The frozen-probe literature warns that a network with random weights often reads as much as the pretrained one
    (arXiv 2608.10295). The random-weight twin is therefore part of the rule, not a side note.
- **The model.** 3DINO-ViT (Xu et al., npj Digital Medicine 2025): a 3D ViT-Large (patch 16, 1,024 numbers per
  token), DINOv2-style self-distillation on about 100,000 3D scans (MRI, CT, PET; many organs), adapted to 112³ inputs.
  - The PC's checkout of AICONSlab/3DINO (revision 85bd4435c1b2) and its weights (`3dino_vit_weights.pth`, SHA-256
    b68dde2e4356…), loaded strictly by the repository's adapter (`models/three_dino.py`). The backbone is exported once
    on the PC (`save_pretrained`: its weights and settings), so the cluster needs only the upstream model code.
  - **The twin:** the same architecture with random weights, model seed 0 (the rule); seeds 1 and 2 described.
  - Licence CC BY-NC-ND 4.0: frozen features for research only; no derived weights are made or shared.
- **Input**, as 3DINO's own evaluation pipeline, with three changes needed by our bank:
  - Each subject's 2 mm T1 from `adni/bank_n4_96`, the scans our codes and the T1 components read.
  - **Background:** the bank's T1 is z-scored inside the brain with 0 outside, so the background would sit inside
    the tissue range. 3DINO was trained on scans whose background is the darkest value. Each scan's outside-brain
    voxels (exactly 0) are set to its lowest brain value.
  - Then 3DINO's steps: intensities windowed to the scan's 0.05th–99.95th percentiles and mapped to [−1, 1]; the brain
    cropped; resized to 112³ (trilinear); RAS order (the bank's).
  - **One crop box for everyone:** 3DINO crops each scan to its own foreground. Here the box is the bounding box of
    stage 156's domain, the same for every subject, so each token covers the same place in every scan (rigidly
    aligned). A token covers about 25 mm.
  - TF32 arithmetic is switched off, so the PC and the cluster compute the same numbers.
- **Features.** For each scan, the 343 tokens (7 × 7 × 7) and the class token.
  - **Through grid parcels (the rule):** for each of stage 156's 16 GEO16 parcels (`adni/stage156/work/parcels.npz`;
    k-means on coordinates, no labels), the mean of the tokens over the parcel's voxels (each 2 mm voxel takes the
    token that covers it). *Withdrawn by amendment A1 (14 Dec 16:34, before any result): the rule reads each
    parcel's tokens side by side, without averaging; this average is described, as AVG16.*
  - **Whole brain (described):** the class token, and the mean of all tokens.
  - Each feature set (1,024 numbers) is reduced as stage 156 reduces a crop's voxels (`pcs`): the top 64 components,
    fitted on the bank's training-split subjects, applied to stage 156's 1,019 subjects.
- **Subjects, targets and readout:** stage 156's 1,019 subjects and the own parts of its FreeSurfer groups, rebuilt
  exactly (stage 179's `subjects_156`, as stages 199 and 203); stage 156's `read_crop` (cross-fitted kernel ridge,
  its folds, per-column R², columns weighted by variance within a group). The out-of-fold predictions are kept in
  memory, so the rule's gains get intervals.
- **Checks (the job stops if any fails):**
  - stage 156's subjects and targets rebuild exactly;
  - **the intensity bar recomputes:** the anatomical T1 components' reads, MT-MTL and DG-DGM own parts, within .005 of
    stage 156's `score.json` (.0832 and .1372). This checks the targets, the readout and the work folder;
  - **the cluster runs the PC's model:** the exported weights' SHA-256, and the pretrained model's tokens for a fixed
    synthetic volume equal the PC's (largest difference at most 1e-3 of their spread);
  - **the model sees our scans:** the pretrained model's best GEO16 parcel reads VENT's raw measures at least .50 (the
    same parcels' T1 components read up to .70). A failure means the input is wrong, not that 3DINO lacks anatomy;
  - every token is finite.
- **Rule R211** (own parts of MTL and DGM; the best GEO16 parcel per group, pretrained and twin each selected the
  same way):
  - **3DINO reads a group** when its best parcel's own-part read is at least .05 above both the twin's best parcel and
    the anatomical T1 components (.083 MTL, .137 DGM): at least .133 for MTL and .187 for DGM, and at least twin + .05.
  - **Verdict:** **it reads them (MTL, DGM)**; **partly** (one, named); **it does not**.
- **Noise, before the rules.** Stage 200's selection null (the best of 64 parcels with the subjects shuffled, the same
  readout, the same 1,019 subjects) read about zero for every group. The best of 16 should be no higher. The twin is
  selected the same way, so that comparison is like for like. The T1 bar has no selection, so the gain over it is
  favoured by up to the selection null's best read, which this job measures again (below).
- **Described:**
  - every parcel's raw and own-part reads for every group, pretrained and the three twins;
  - the whole-brain reads (class token, mean token);
  - the same GEO16 parcels' T1 components (stage 156: best MTL .066, DGM .032, VENT .213), recomputed;
  - **a selection null:** the pretrained parcels' features with the subjects shuffled once (seed 211), best parcel per
    group;
  - 95% intervals from 1,000 subject resamples of the out-of-fold predictions: the pretrained best parcel's read, and
    its gain over the twin's best (paired, the same subjects);
  - beside our codes (C20 about 0 for both; stage 179's label-free dense code MTL .04–.05, DGM .01–.03), stage 199's
    supervised network (when read) and the two segmenters' agreement (.32, .51).
- **What follows.**
  - **It reads them, or partly:** pretraining on far more scans holds anatomy that our 1,500 scans do not teach. Next,
    the user decides (rules first): the same check on a brain-only contrastive model (3D-Neuro-SimCLR, MIT licence),
    then whether to start our two-view training from a pretrained backbone. 3DINO's licence makes publishing a
    fine-tuned 3DINO awkward.
  - **It does not:** a model trained on about 100,000 scans, read frozen through grid parcels, does not hold these
    parts either; scale alone is not the missing piece for this kind of model. Whether to check a brain-only model
    before concluding is the user's decision.
- **Expectation** (before any result; confidence low): **it does not** for MTL; DGM possibly partly. Self-supervised
  objectives are built to ignore small differences, a token covers about 25 mm, and frozen probes of brain-MRI models
  rarely beat their random-weight twins.
- **Limits (before any result):**
  - One model, frozen, one input size. A token covers about 25 mm, so the hippocampus spans one or two tokens.
  - 2 mm scans resized to 112³; 3DINO's pretraining scans were mostly at their native resolution.
  - The background change and the shared crop box depart from 3DINO's own pipeline (both needed, as above).
  - Whether ADNI scans were among 3DINO's pretraining data is not checked (the paper lists its 35 studies).
  - The own-part targets share stage 208's construction (stage 199's note of 14 Dec 15:50): absolute reads may be a
    few hundredths low; the twin comparison is like for like.
  - Reading frozen features through a kernel on 64 components measures what is easy to read; a fine-tuned model
    could hold more.
- **Run and data.**
  - One Run:ai job (`burden-s211`, 1 GPU of any type, 16 CPU cores, 64–128 GB), submitted only with the user's OK
    after the build.
  - 3DINO's upstream model code and the exported backbone are copied from the PC to the cluster. No ADNI data moves.
  - Tokens and parcel features stay on the cluster (`adni/stage211/`). Only `score.json`, `rules.txt` and the log
    come back, each checked for subject IDs.
  - `main()` returns nothing, and the job script always exits 0.
  - Files go under `causal/stage211/`.
- **Built 14 Dec 16:26, before any ADNI data was touched.** Hashes: 52368bdd4c08 score211.py; 88e9800b1e53 test_score211.py; b6807fa27b6d job_s211.sh; 148e598aba7c submit_s211.sh; 6fecc4338698 wait_s211.sh; 7835746a18ba models/three_dino.py (copied to the cluster as three_dino.py); 3DINO's upstream code at 85bd4435c1b2 (vision_transformer.py c1023169cae1).
  - **The backbone, exported on the PC** (`score211.py export`, in `vqvae-env`: torch 2.0.0, omegaconf 2.3.1): `/data/natalia/dino/stage211_backbone/` holds model.pt (7e1c1504b52a…, from `3dino_vit_weights.pth` b68dde2e4356…), config.json (5ff612ae33c4) and parity211.json (08f62697f2d1: the fixed-volume fingerprint, 268 numbers). The cluster loads this folder, so it needs no omegaconf.
  - `test_score211.py` passes (`test_score211.log`, about 13 minutes on the PC's RTX 3090) with no ADNI data:
    - **Helpers:** a change inside one 16³ block moves only token 83 of 3DINO's own patch embedding, the token `token_of_voxels` gives that block (C order over the scan's axes); `token_of_voxels` agrees with the trilinear resize for 40 of 40 random voxels of an 80 × 88 × 78 box; parcel pooling equals the mean over the parcel's voxels exactly; the background maps to −1; `kernel_pred` is `kernel_r2`; R211's verdicts fall on either side of the bar and of the twin.
    - **End to end** on stage 197's stand-in builder with GEO16 parcels (112 fake subjects, 40³ grid; the VENT check switched off there): every check passes, the intensity bar recomputes exactly, the fixed-volume tokens equal the export's, every part of the report prints, no ID-like string. The reads at n = 112 mean nothing; for the record, both 3DINO and its twin read the stand-in's raw parts (.2–.5) and no own part (below 0).
    - **The checks bite:** a stage 156 read moved by .1, a fingerprint moved by 1% of its spread, and an impossible VENT check each stop the job.
  - **Timing at the real size (estimate):** 1,552 scans through four networks (forward passes only), then about 5,400 kernel reads at n = 1,019 over 32 workers: well under an hour.
- **Amendment A1, 14 Dec 16:34, before any result** (nothing has been submitted; the job has never run). The user asked "wait are we averaging instead of dense readouts?", I recommended reading the tokens side by side within each parcel, and the user said "yes".
  - **Why.** At the real size each GEO16 parcel overlaps 31–41 tokens (by the PC's approximate domain). Averaging them could wash out a signal held by two or three tokens near the hippocampus or the thalamus, so a "does not" from the averaged version would say little. Stage 156's T1 components, the bar, reduce a parcel's raw voxels without averaging them; the dense version treats the tokens the same way.
  - **The rule's features, now:** each token that covers any parcel voxel goes to the parcel holding most of its voxels (ties to the lower parcel number). Every brain token (about 268 of 343) then belongs to exactly one parcel, 9–23 tokens each. A parcel's feature is its tokens side by side, in token order (about 17 × 1,024 numbers), reduced to 64 components (stage 156's `pcs`) and read with the kernel readout, as before.
  - **Described, added:** the averaged parcels (the version first written, named AVG16 in the report), and the whole map (ALL: every brain token side by side, reduced to 64 components). The class and mean tokens stay described.
  - **Unchanged:** the twin and its selection, the bar (.083, .137), the margin (.05), the checks (the VENT check now uses the dense parcels), the selection null (now on the dense parcels), the intervals, the expectation.
  - **Limits, added:** the assignment cuts a structure at a parcel's edge as the parcels cut voxels; 64 components of about 17,000 numbers keep only the largest directions, as they do for the T1 voxels.
- **A1 built 14 Dec 16:55.** Hashes: 77cbc7234d5b score211.py; 5c6fb78402b8 test_score211.py (job_s211.sh, submit_s211.sh, wait_s211.sh, the adapter and the exported backbone unchanged). The first build's test log is kept as `test_score211_before_a1.log`.
  - `test_score211.py` passes again (`test_score211.log`), adding: each token goes to the parcel holding most of its voxels (checked against counts), and a parcel's tokens are gathered side by side in token order; the report holds the dense parcels (the rule), the averaged parcels (AVG16), ALL, CLS and MEAN; the stand-in's 251 brain tokens split 7–19 per parcel; the three checks still bite.
- **Submitted 14 Dec 16:56** as `burden-s211` (one GPU of any type, 16–32 CPU cores) with the user's OK ("yes" to A1, deleting CREATE's run-3 copy, the test, the dry run and the submission). The read-only checks passed first (`DRY=1`). Copied with checksums into `stage211/` on the cluster: score211.py (77cbc7234d5b), three_dino.py (7835746a18ba), stage156_score.json (bdc90e3757a0), job_s211.sh (b6807fa27b6d), the backbone (model.pt 7e1c1504b52a, config.json 5ff612ae33c4, parity211.json 08f62697f2d1) and 3DINO's dinov2 package (85bd4435c1b2; three of its files checked). Started 16:56 on a V100 32 GB. `wait_s211.sh` watches it.
- **Read 14 Dec 18:08** (`burden-s211`, one V100, 16:56–18:05). No subject ID in `score.json`, `rules.txt` or the log; copied to `run/`.
  - **Checks pass:** subjects and targets rebuilt; the intensity bar recomputed exactly (.0832, .1372); the cluster ran the PC's model (fixed-volume tokens within 2.6e-6 of their spread; torch 2.3.1 there, 2.0.0 on the PC); 3DINO reads VENT's raw measures at .77 (GEO16_02; needs .50). Box 80 × 96 × 79 bank voxels, tokens about 24 mm, 266 brain tokens, 10–20 per parcel.
  - **R211: IT DOES NOT.**
    - MTL: 3DINO's best parcel (GEO16_09) reads .086 [.065, .105]; its twin .073 (gain +.013 [−.003, +.029]); the bar .083; it needed .133.
    - DGM: 3DINO (GEO16_02) .094 [.074, .114]; its twin .042 (gain +.053 [+.037, +.069]); the bar .137; it needed .187.
    - The selection null's best parcel reads about 0 for every group.
  - **Described:**
    - The three twins agree (MTL .071–.077, DGM .040–.043, VENT .296–.305): the random-weight floor is stable.
    - The same parcels' T1 voxel components: VENT .213, MTL .066, DGM .032.
    - So, read through the grid parcels, pretraining adds about .05 for DGM (.094 against the twin's .042 and the same parcel's intensities .032), nothing for MTL (.086 against .073 and .066), and little for VENT (.317 against .30).
    - **Averaged parcels:** 3DINO VENT .294, MTL .055, DGM .112; twins .13–.15, .014–.015, .030–.033. Averaging costs the random network most of what it reads, and costs 3DINO little (its DGM reads more averaged, .112, than side by side, .094).
    - **Whole brain:** every brain token side by side (ALL) VENT .193, MTL .029, DGM .032; class token .135, .005, .021; mean token .171, .012, .031. Pooled into one vector, 3DINO keeps almost none of the MTL and DGM own parts, like our codes.
    - Raw parts (3DINO / twins / T1 of the same parcels): VENT .77 / .74–.75 / .70; MTL .37 / .29 / .25; DGM .47 / .40 / .38.
    - Beside stage 199's supervised network (MTL −.03, DGM .03): frozen 3DINO read through parcels reads more of both.
  - **Against the expectation** (it does not for MTL; DGM possibly partly): right for MTL; DGM fell short of "partly", beating the twin by .05 but not the anatomical bar.
  - **What follows**, as the rules say: a model trained on about 100,000 scans, read frozen through grid parcels, does not hold these parts well enough to pass either; scale alone is not the missing piece for this kind of model. The described reads add two things: what pretraining does carry for DGM sits in the regional tokens (.09–.11 through a parcel) and is lost when the scan is pooled into one vector (.02–.03); and MTL's own part is not there at any level. Whether to check a brain-only model before concluding is the user's decision.
  - The own-part construction note (stage 199, 14 Dec 15:50) applies here too: absolute reads may be a few hundredths low; every comparison above is like for like.
