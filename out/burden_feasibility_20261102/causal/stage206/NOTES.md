### Stage 206: does adding a reconstruction term to the 2 mm 20-unit contrastive recipe make its seeds agree more and memorise less, without costing anatomy? (training; rules written 14 Dec, before this stage's code exists or any of its runs; the user said "can we test: 1, 5,6 and 7 please" to the memorisation options, multiview-crl-b9)

- **Why.**
  - Stage 184: the 20-unit 2 mm autoencoder's seeds agree .89, the contrastive seeds .72. Stage 188: the
    autoencoders' own parts are not memorised; the contrastive code's are.
  - Stages 141, 154 and 181: the contrastive code holds content the autoencoders cannot predict.
  - Chen, Luo & Li 2021: easy features suppress others in contrastive losses, much less in reconstruction.
  - A mixed objective might keep both: reconstruction pins the code to the image, the contrastive term keeps what the
    autoencoder misses.
  - **Known before these rules:** stages 184, 187–189, 193, 196 and 201's results; stage 202 not yet read.
- **Arm R.** Stage 131's 2 mm recipe (as stage 205 lists it) with one change, `--recon-weight auto`:
  - Each view's exported code (its 20 units) goes through its own decoder, which rebuilds that view's clean stored
    image (the scan channel, before the jitter, at 96³). The decoder is stage 144's 2 mm autoencoder's, unchanged: a
    linear map to 64 × 6³, then four stride-2 transposed convolutions with GELU.
  - The loss is stage 120's: squared error weighted by the foreground (1.1 inside the brain, 0.1 outside), averaged
    within subject. It is averaged over the two views.
  - The weight is set once, at step 1, so that the term's value equals the global InfoNCE term's, and then fixed. It
    is logged.
  - The decoders train with the encoder; only the encoder's code is exported. The decoders are saved for later reads.
  - Seeds 42, 1, 2; a checkpoint every 2,000 steps (`--keep-checkpoints`); the rules read step 20,000.
  - The trainer is a copy of stage 202's `warm.py` with the flag added, off by default. With it off, the copy must
    leave the original's model exactly (checked before submission).
  - Three A100 jobs, then one CPU scoring job. Each needs the user's OK.
- **Reference.** C: stage 131's codes, seeds 42, 1, 2. The 20-unit 2 mm autoencoders (ae20, seeds 42, 1, 2) are
  described beside them.
- **Scoring, gates and rules:** stage 205's exactly (rules B, S, A, F against C, the same margins and words).
- **Reading (fixed before results):**
  - **A remedy:** S agree more, A and F each level or gains (B reported; a remedy here need not memorise less).
  - **Agreement at a cost to anatomy:** S agree more, and A or F costs anatomy.
  - **No gain in agreement:** S no difference or agree less, and A and F each level or gains.
  - **Costs anatomy, no gain:** S not "agree more", and A or F costs anatomy.
  - Anything else is described as it comes.
- **Plain explanations, named before the results:**
  - **The term dominates:** if reconstruction takes over, the code becomes the autoencoder's, agreeing more but
    losing the contrastive-only content. Described: how much of R's code ae20 predicts, and how much of C's R
    predicts (stage 184's a, onto and from).
  - **Style enters the code:** each view rebuilds its own image, so view-specific style may enter the code. Described:
    the code's cross-view agreement (T1 code against FLAIR code) against C's.
  - **The weight:** one weight, set by a rule, not tuned. A miss may be the weight.
- **Described:** rule M on R alone; P and per-direction agreement; anatomy on held-out subjects; the step-20,000 log
  lines and the reconstruction loss.
- **Expectation (before results), low confidence:** agreement at a cost to fine anatomy: D about +.08, Δ_A level,
  Δ_F about −.02, memorisation less (Δ_B about +.10).
- **Built (14 Dec, multiview-crl-b9; no run).** Arm R runs from stage 205's files: the same `warm.py` (74ad37258a12;
  `--recon-weight auto`: two `ReconDecoder`s, stage 144's decoder; the weight set at step 1 to the global term's
  value over the reconstruction term's, logged and saved with the decoders in each checkpoint), `job_train.sh R SEED`,
  stage 205's scoring job and `remedies.py` (stage 206's reading for R), and `submit_s205.sh`. Its runs write under
  `adni/stage206/` on the cluster; the rules are read into `causal/stage205/rules.txt` with stage 205's arms.
- **Submitted 14 Dec 12:27 (multiview-crl-b9)** with stage 205 (see its notes): `burden-s206-r-s{42,1,2}`, A100; scored and read by stage 205's `wait_s205.sh`.
- **Resubmitted 14 Dec 17:50** with stage 205 (see its notes): any GPU type, a preempted run restarts from step 0.
- **Scored with stage 205 (15 Dec 13:21), read 13:30 (multiview-crl-b9).** `causal/stage205/rules.txt`. Gates pass. Trained on V100-32GB; C on A100.
  - **Reading: A REMEDY.** S agree more: D +.051 [+.046, +.056] (a .775 against .724). A level (Δ_A −.001 [−.007, +.007]; held-out −.009). F level (Δ_F +.006 [−.002, +.015]). B memorises less (Δ_B +.286).
  - Expectation (agreement +.08 at a cost to fine anatomy, Δ_B about +.10): direction right, size of agreement smaller, no anatomy cost, memorisation fell more.
  - **Plain explanations:**
    - *The term dominates*: partly. The 64-unit autoencoders predict R's code .81 against C's .74 (ridge .71 against .60), so R moved toward the autoencoder code, but its anatomy is level with C's on the measures' own parts too. The rule-named measures (ae20 onto R; R onto C and C onto R) were not computed by the scorer; they need a cluster job.
    - *Style enters the code*: consistent. R's whole-code T1–FLAIR match is lower than C's (training .88 against .96; new subjects .70–.72 against .81–.82).
    - *Why memorisation fell*: R's seed-specific part is small (own-part match on training subjects .18–.22 against C's .57–.72), but what is left is still mostly memorised (share .82–.86 against .68–.78). Less memorisation here means less seed-specific code, not a seed-specific part that generalises.
    - *The weight*: one rule-set weight; not tuned.
- **Qualified by stage 219 (15 Dec 14:36, multiview-crl-b9).** The reading "a remedy" stands under this stage's
  rules, but stage 219 finds that R's extra seed agreement is scan-specific content that every seed learns the same
  way. It displaces part of the content T1 and FLAIR share: rule K loses part (D_K −.092, kept share .34), and rule H
  reads shared content displaced (Δ_s −.060). So R is not a fix for the shared content. Stage 220's cross-view arm X
  tests the version without the scan-specific reward.
