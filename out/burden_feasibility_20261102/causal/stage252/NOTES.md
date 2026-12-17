# Stage 252: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

Claimed 17 Dec 13:01 by a session (1ffe2e43) that desktop session 6abc8f08 started after the 17 Dec evaluation. The
task came from that session, not from the user, so nothing here is submitted without the user's OK.

### Stage 252: do frozen features from public pretrained 3D networks read ADNI's medial temporal and deep grey own parts better than the scan's own components, box by box? (no training; one GPU job; rules written 17 Dec 13:01, before any of its code and before any result)

- **What the result decides:** whether the two-view (T1–FLAIR) training should start from public pretrained features
  instead of random weights.
- **Why.**
  - An **own part** is a FreeSurfer measure minus what the other measure groups predict of it. No code in the study reads
    the medial temporal (MTL) and deep grey (DGM) own parts well. The best grid boxes' T1 components read MTL .100 and
    DGM .140 under stage 235's corrected readout (.094 and .136 under the original one, stage 212), and the contrastive
    codes read about the same or less (stages 213, 218, 235).
  - The anatomy is in the scans: a second segmenter, SynthSeg, agrees with FreeSurfer on these parts at r² .32 and .51
    (stage 191).
  - More loss tuning, more steps and finer voxels have not helped. Features learned elsewhere, on many more or very
    different scans, are the remaining cheap thing to check before more training is spent.
  - Stage 211 checked one model (3DINO, 24 mm tokens, 16 large parcels) and it did not pass. It never read the 256 boxes,
    where these parts show.
- **The three networks, all frozen.**

  | name here | network | trained on | trained how | source and licence |
  |---|---|---|---|---|
  | anatomix | 3D U-Net, 16 output channels at the input's voxel size | synthetic volumes of random shapes only | contrastive, between two renderings of the same shapes | github.com/neel-dey/anatomix at 4c86aeeca5e4, `model-weights/anatomix.pth` (sha256 1365d7b6e44d), MIT |
  | MAE | ResEnc-L encoder | OpenMind: 114,000 head scans from 800 OpenNeuro datasets | masked autoencoder, 1,000 epochs | huggingface.co/MIC-DKFZ/SSL3D-checkpoints at 6ad2c6cd2dc3, `ResEnc-L/DKFZ_MAE` (sha256 2703b81cb77d), CC BY 4.0 |
  | SimCLR | the same ResEnc-L encoder | OpenMind | contrastive, between two crops of one scan, batch 120, 191 epochs | the same repository, `ResEnc-L/PVG` (sha256 47b8c5e75c81), CC BY 4.0 |

- **ADNI is absent from their training data, as far as can be checked (17 Dec).**
  - anatomix saw synthetic volumes only.
  - Both ResEnc-L files name OpenMind as their dataset (number 745). OpenMind's table lists 113,921 images from 800
    OpenNeuro datasets. For 796 of them OpenNeuro gives the title, authors, references, acknowledgements and funding,
    and none names ADNI.
  - The other four are closed or deleted there (440 people: 249, 124 aged 8–18, 59 and 8). Their file names and subject
    names do not look like ADNI's.
  - 268 images carry "ADNI" in their file name (three datasets, 259 people aged 18–72). It is a scan-protocol label
    (`acq-ADNI`, `acq-2dADNI2`), not a source.
  - No subject folder in the table is shaped like an ADNI subject number.
- **Not used, and why.**
  - **3D-Neuro-SimCLR, which stage 211's notes name as the next model, must not be used for any claim about new
    subjects.** Table 1 of its paper (arXiv 2509.10620) lists 3,028 ADNI patients (21,778 T1 scans) among its 18,759
    pretraining patients. It has very likely seen the people we score.
  - The other contrastive ResEnc-L files in the same repository are not plain label-free contrastive models:
    VoxCon (Datamen) is supervised by SynthSeg's structure labels; CVA (The Latent Campus) and NTUST mix in a masked
    autoencoder; VCL (Isikun) links only to face-recognition code.
- **The random twins.** Each architecture with random weights (PyTorch's own initialisation, which is also where nnssl
  starts; seed 0). The twins are made once on the PC and copied, so both machines run the same ones.
  - MAE and SimCLR share one twin: same encoder, same input.
  - anatomix's twin normalises each scan by its own statistics, because an untrained network has no stored ones.
  - One seed is enough: stage 211's three twins agreed within .006.
- **Input: each subject's T1 from the 1 mm bank (`adni/bank_n4_192`), prepared as each network's own code prepares it.**
  - **Background:** the bank is z-scored inside the brain with 0 outside, so the background would look like tissue. Each
    scan's outside-brain voxels are set to its lowest brain value (as stage 211).
  - **Intensities:** ResEnc-L: cut to the brain's bounding box, then z-scored over that whole box, background included
    (nnssl's plan for both files: `ZScoreNormalization`, `use_mask_for_norm` false, 1 mm). anatomix: scaled to 0–1 by the
    scan's lowest and highest value, unclipped (its own skull-stripped brain example).
  - **Axis order:** (z, y, x), as both toolkits' readers hand scans to the network.
  - **One window for everyone:** 160 × 192 × 160 mm, the bounding box of stage 156's domain (80 × 96 × 79 voxels of
    2 mm) with one more slice, run through the network in one pass.
- **Features, per box (stage 212's 256 boxes, about 21 mm a side).**
  - anatomix: its 16 output channels, averaged over each 2 mm voxel of the box.
  - ResEnc-L: the encoder's maps at 4 mm (128 channels) and at 8 mm (256 channels). Each cell goes to the box holding
    most of its 2 mm voxels (stage 211's rule; ties to the lower box number). These are the two levels that still
    divide a box: a 16 mm cell is nearly as large as a box. At 4 mm a cell holds 128 numbers for 64 input voxels, so
    detail need not be lost there; the 2 mm level would be four times the data.
  - A box's numbers lie side by side, without averaging, and are reduced to 64 components (stage 156's `pcs`: fitted on
    the bank's training subjects, applied to stage 156's 1,019).
- **Readout:** stage 235's corrected readout, unchanged. In each outer fold the box with the best training-fold score
  predicts the held-out fold; for ResEnc-L the box and the level are chosen together. The twins are chosen the same way.
- **The bar:** the same 256 boxes' 2 mm T1 components, recomputed in the job (stage 235: MTL .100, DGM .140). The 1 mm
  boxes read a little less (.093 and .136, stage 243), so the 2 mm bar is the stricter one.
- **Rule R252 (one rule).** A network **reads a group better** (MTL or DGM) when its read is at least .05 above the bar
  and at least .05 above its random twin, and both gains' paired 95% intervals (1,000 subject resamples) lie above zero.
  - At the published bar the marks are MTL .150 and DGM .190.
  - The verdict names each network and group that reads better, or says **none**.
- **What follows (fixed now).**
  - **Any network reads a group better:** starting the two-view training from that network is worth proposing, with its
    own rules; the user decides.
  - **None:** this gives no reason to start the two-view training from public pretrained features, and no further public
    network is screened without a new reason.
- **The margin is checked against noise before any ADNI run** (`noise252.py`, synthetic data only), on stage 235's
  simulated table at n = 1,019 and with the corrected readout.
  - **No network holds more:** the bar, the two twins and the three networks see the same own parts equally well, each
    through its own noise. Count the runs in which any of the six calls passes.
  - **The margin stays .05 if that happens in at most 5% of runs;** otherwise it rises to the smallest multiple of .005
    that meets 5%.
  - **Described:** how often a network that truly reads .05, .075 or .10 more passes.
- **Gates** (any failure stops the job with no verdict):
  - G1: stage 156's 1,019 subjects and targets rebuild exactly.
  - G2: the bar reproduces stage 235's corrected T1 reads (VENT, MTL, DGM) within .002.
  - G3: the two banks hold the same subjects in the same order, and stage 190's alignment check passes on the 1 mm grid
    (r at least .99, and better than any one-voxel shift).
  - G4: the cluster runs the PC's networks: every weight file's sha256, and each network's features for a fixed synthetic
    volume within 1e-3 of their spread.
  - G5: every feature is finite, and each pretrained network's best box reads the ventricles' raw measures at .50 or more
    (T1's boxes read .64, stage 234). A failure means the input is wrong, not that the network lacks anatomy.
- **Described, not ruled on:** VENT; each ResEnc-L level alone; each box's channels averaged over the box instead of side
  by side (stage 211's second read); the boxes and levels chosen; the share of a chosen box's feature variance that 64
  components keep (stage 245's lesson).
- **The stand-in test must show, before any ADNI run:**
  - the rebuilt ResEnc-L encoder gives the official code's numbers;
  - a change inside one box moves that box's features most, in every network and level (axis order and grid);
  - a pretrained network that holds no more than T1 does not pass; one given extra own-part signal passes; and one whose
    twin holds the same extra signal does not;
  - each gate stops the job.
- **Expectation** (before any result; confidence moderate): **none**. Each network lands within about .03 of the bar for
  MTL. If anything passes, it is MAE on DGM (about one chance in six). Frozen features of brain-MRI networks have rarely
  beaten their random twins by much, and 3DINO gained nothing on MTL.
- **Limits** (before any result):
  - ADNI's scans here are skull-stripped. Only 5% of OpenMind's T1 scans are marked as brain-extracted, so our input is
    unusual for MAE and SimCLR.
  - The publisher says its sister OpenMind models are meant for fine-tuning, not for use as fixed feature extractors. A
    "none" is about frozen features; it does not say what fine-tuning could reach.
  - A kernel on 64 components reads what varies most in a box's features. Content outside them is missed.
  - Both encoders see beyond the box. That alone should not give a pass: the box's and the whole brain's T1 components
    together read .110 and .171 (stage 234), below both marks, and the twin sees the same window.
  - T1 only. FLAIR's boxes read about half as much (.044 and .060), so T1 is the easier case.
- **Run and data.** One Run:ai job (`burden-s252`, 1 GPU of any type, 16–32 CPU cores, 64–128 GB), submitted only with
  the user's OK. It reads both banks and stage 156's work folder. The features never leave the job's memory. Only
  `score.json`, `rules.txt` and the log come back, each checked for subject IDs. Files: `causal/stage252/` here;
  `stage252/` and `adni/stage252/` in the cluster checkout.

### Build record (17 Dec, finished 15:50; made-up data and public files only, no ADNI scan was read)

- **The margin stays at .05** (`noise252.py`: 120 simulated tables at n = 1,019; `noise252.json`, `noise252.log`).
  - **When no network holds more,** no run of the 120 has a pass at .05; at .03, 4% have one. Such a network's gain
    spreads with an SD of .019–.021, and its interval is .061–.065 wide.
  - **What the rule can see:** a network that truly reads .05 more passes in about one run in three, .07 more in about
    three in four, and .095 more in 97%. So a "none" speaks against gains of about .10, not against gains of .05.
  - The simulation does not model the choice of a box. In the job every family chooses its box on training folds only.
- **Code.** `nets252.py` (the networks, their inputs, their maps and the export), `score252.py` (the job's scorer),
  `job_s252.sh`, `submit_s252.sh`, `wait_s252.sh`. `anatomix_network.py` is anatomix's own `network.py`, unchanged (sha256
  a742c4096ce7, MIT licence in `ANATOMIX_LICENSE`).
- **The stand-in tests pass on this code** (`test_score252.py`, run by `run_test252.sh`; random weights, 1,019 made-up
  subjects; `test_basics.log`, `test_plain.log`, `test_planted.log`).
  - **Places:** on the real 1 mm grid with the real 256 boxes, a change inside one box moves that box's features most,
    for six boxes, all five networks and every level.
  - **Holds what T1 holds:** a network that hands the scan on unchanged reads what the bar reads (MTL .206 and .206, DGM
    .201 and .204). It beats its random twin by .20 and does not pass.
  - **Holds more, and its twin does not:** with DGM signal hidden at the scale of one voxel, "mae" reads DGM .508 against
    the bar's .204 and its twin's .018, and passes. "simclr", made blind to it, reads .017 and does not.
  - **Holds more, but so does its twin:** "anatomix" reads .465, its twin .484: no pass.
  - **Gates:** each of G1 to G5 stops the job with no verdict.
- **The real networks are exported and checked** (`nets252.py export`, 15:43, `export.log`; the files are in
  `/data/natalia/dino/stage252_networks`).
  - **The rebuilt ResEnc-L encoder gives the official code's maps exactly** for both checkpoints (difference 0).
  - **Places, on the real weights** (`test_networks.log`): the changed box moves most in every network and level. Its lead
    over the next box is smallest at 8 mm (MAE 1.4- to 2.9-fold, SimCLR 4.3- to 8.1-fold).
- **One limit in the tests was changed, before any ADNI result.** The features are stored as float16. The first version
  let the worst cell be off by 2% of its channel's spread; MAE failed it at 3.0%, through one extreme cell. The test now
  limits what matters, the share of a channel's variance that rounding takes, to 1 in 10,000. It is at most 2.2 in a
  million in every network. The scorer did not change.
- **No few channels rule the 64 components.** They are taken on unscaled channels, and MAE's channels differ 70-fold in
  spread. On made-up scans its 128 channels at 4 mm still act like 82 equal ones, and the largest holds 2% of the
  variance (SimCLR 90 and 3%; anatomix 13 of 16 and 14%).
- **The dry run is clean** (`DRY=1 bash submit_s252.sh`, 15:47; it only reads): the inputs are on the cluster, the boxes
  and modules there are the PC's, and no earlier job, result or log exists. Nothing was copied or submitted.
- **Submitted 17 Dec 15:50 with the user's OK** ("Submit it"): `burden-s252`, one V100 on dgx1-c.
- **Cost (an estimate):** one GPU for 1.5 to 2 hours. A network takes about 0.1 s a scan on the PC's RTX 3090; most of the
  time goes to reading the 1 mm scans and to 4,352 kernel readouts on 16–32 cores.
