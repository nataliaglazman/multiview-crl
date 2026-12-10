# Stage 123: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 6545–6638 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 123: on the synthetic main bank, is a reconstruction code of the same width as complete, as free of style, and as good an adjustment set as the contrastive code? (rules written 4 Dec about 11:35, before its code ran and before any result; the user asked "how can we compare the contrastive vs autoencoder codes in a causal sense for the paper?", then "let's do 1 as well")

- **Why.** The theory says two views identify the content they share, and a contrastive code keeps that content while
  dropping each view's style. A reconstruction code must keep whatever rebuilds the image, style included. On the bank
  the causal model is known, so the two can be compared on identification and on the causal estimates.
- **The autoencoder:** `causal/stage123/ae_bank.py`.
  - **Encoder:** the recipe's, unchanged: the two conv backbones with the residual channel, TailCode pooling and the
    shared head; the code is its first N units.
  - **Decoders:** one per view. A linear map from the N units to 64 × 4³, then four stride-2 transposed convolutions
    to 64³, rebuilding that view's scan from its own code.
  - **Loss:** squared error weighted 1.1 where the scan is non-zero and .1 elsewhere, averaged within each subject (the
    ADNI baselines' loss). No contrastive term, code batches, prediction term or jitter.
  - **Training:** AdamW at the recipe's 1e-4, batches of 32 subjects drawn uniformly, 20,000 steps, with an eval of
    the validation reconstruction loss every 2,000.
  - **Seeding:** the encoder's starting weights are the ones `causal_bundle.py --untrained` rebuilds for the run, so
    the floors match.
  - **Format:** saved in warm.py's run format, so every scoring tool reads it unchanged.
- **Arms:** AE8, 8 units at seeds 6–15 (stage 76 B's seeds); AE10, 10 units at seeds 66–75 (stage 97's). On A100s,
  five runs per job (four jobs), as the references ran.
- **References:** stage 76 B's recipe at 8 units (seeds 6–15) and stage 97's 10-unit codes (seeds 66–75): the same
  bank, seeds and GPU type.
- **Measures** (existing tools, unchanged):
  - completeness: stage 96's kernel readout (the last value and the ventricle–burden pair at least .40 in both
    views); the linear hold rule is described;
  - style: `style_audit.py`, each view's gain, bias and noise read from the code (ridge R²), against the other view's
    (the null) and the untrained floor;
  - the causal benchmark, stage 95's (`eval.causal.tabular_benchmark --view each`): the effect's bias with the rbf
    learner (AIPW), and the image–tabular F1 of discovery with the rbf decoder.
- **Rule I, identification.** Per width, count the complete codes of 10.
  - **contrastive − autoencoder ≥ 3 at both widths: the contrastive code identifies the causes more often.**
  - **|contrastive − autoencoder| ≤ 1 at both widths: no difference.**
  - Otherwise unresolved. The references read 6 of 10 at 8 units (stage 110's summary) and 10 of 10 at 10 (stage 97).
- **Rule S, style.** Per code, the largest of its six own-style R² (gain, bias and noise, both views) minus the other
  view's at the same latent. Take the median over each arm's 10 codes.
  - **At least .30 in both arms: reconstruction keeps each view's style.**
  - **At most .10 in both arms: it drops style too.**
  - Otherwise unresolved. Contrastive codes read style at .05 or less (finding 2).
- **Rule E, adjustment.** Per width and view, the mean effect bias over the 10 codes (rbf learner): autoencoder minus
  contrastive.
  - **At least .02 in both views at both widths: the contrastive code is the better adjustment set.**
  - **Within ±.01 in both views at both widths: no difference.**
  - Otherwise unresolved. For scale: 8-unit codes that hold .067 / .057, that fail .115 / .113 (stage 95);
    10-unit codes .080 / .073 (stage 99).
- **Described only:**
  - discovery F1 with the rbf decoder;
  - the linear hold rule and each factor's own-part R² (which factors the autoencoder drops);
  - the untrained floors in the benchmark;
  - the training curves.
- **Expectation** (confidence moderate):
  - I: the contrastive code identifies more. Reconstruction spends units on the style it must redraw (gain and bias
    move every voxel), and burden's few lesion voxels add little to the reconstruction error, so burden's own part is
    the likely loss at both widths.
  - S: reconstruction keeps style (confidence high).
  - E: the contrastive code is the better adjustment set at 8 units. At 10 units it is unresolved, since the
    autoencoder may keep enough of the causes.
- **Run:** four Run:ai A100 jobs (`burden-s123-ae8-a`, `-ae8-b`, `-ae10-a`, `-ae10-b`), five runs each, about 3–4
  hours. The runs are copied back and scored on the PC: bundles, detect, the kernel readout, the style audit and the
  causal benchmark, a few hours.
- **Files** (`causal/stage123/`): `ae_bank.py`, `job.sh`, `submit.sh`, `wait.sh`, `score.sh`, `summary.py` and tests.
- **Ready, 4 Dec about 11:41; not submitted.**
  - `test_ae_bank.py` passes (3 tests):
    - the run's start is exactly the floor that `code_audit.load_run(trained=False)` rebuilds (encoder and TailCode);
    - the code is the head's first N units, and each decoder rebuilds 64³;
    - the loss is right.
  - `test_summary.py` passes (3 tests): rules I, S and E on stand-in score files.
  - A 6-step smoke run on the PC's main bank trained, and the unchanged `causal_bundle.py` exported it as trained
    (step 6) and as its floor (step 0).
  - The cluster's tracked `warm.py` (69506dc92387, in the scratchpad copy) has every piece `ae_bank.py` uses.
  - Files: `ae_bank.py` 755cbae2615f, `job.sh` c19dc28cd4b5, `summary.py` 3c97498252ad.
  - The user runs `submit.sh` (read-only checks, then four A100 jobs, then `wait.sh` in the background).
- **Submitted by the user, 4 Dec about 11:59** (`wait.sh`'s first line). The runs started about 12:20; Run:ai showed
  "Failed" at 12:09 before they ran, as before. At 15:03, 10 of 20 had logged DONE, with no tracebacks and the
  validation loss still falling (AE8 s6 at step 16,000: .0057 / .0058). `wait.sh` copies the runs back and starts
  `score.sh`, which writes `causal/stage123/summary.txt`.
- **Read 4 Dec 16:41** (`causal/stage123/summary.txt`; scoring ran about 15:45–16:41). **Rules I, S and E all favour
  the contrastive code.**
  - **I, identification:** complete codes (stage 96's kernel readout) number 0 of 10 for reconstruction against 6 of 10
    for contrastive at 8 units, and 0 against 10 at 10 units. Every autoencoder code's kernel last value is −.09 to
    −.02: one own-part direction is wholly missing in all 20. The linear hold rule agrees (0 and 5; 0 and 10).
  - **S, style:** the median largest own-style excess is .84 for reconstruction at both widths (range .79–.86),
    against .01–.02 for contrastive. Every autoencoder code reads its own view's gain, bias or noise.
  - **E, adjustment (rbf learner, mean effect bias):** reconstruction .191 / .213 against .090 / .084 at 8 units
    (+.102 / +.130), and .185 / .201 against .080 / .073 at 10 (+.105 / +.128). Tabular covariates alone give .599,
    the true factors −.005.
  - Described: image–tabular discovery F1 (rbf decoder) is .62 / .59–.60 for reconstruction against .92–.95 for
    contrastive.
  - **Expectation** (I and S for contrastive; E clear at 8 units, unresolved at 10): right for I and S. E is clear at
    both widths, so wrong at 10 units.
  - **Reading.** With the same encoder, width and seeds on the bank with ground truth, a reconstruction objective
    spends its units on each view's style (R² .84) and never keeps every own part. Its effect estimates are about
    twice as biased (.19–.21 against .07–.09), and its discovery F1 is about .3 lower. Even the 8-unit contrastive
    recipe, which is complete in only 6 of 10, beats it on every measure. This is the paper's causal comparison of the
    two objectives.

