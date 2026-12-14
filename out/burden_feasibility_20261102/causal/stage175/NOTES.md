### Stage 175: at 2 mm, does a wider code read anatomy better, for either objective, and does width change the comparison? (2 mm autoencoders at 64 and 512 units; rules written 10 Dec about 17:05, before its code ran and before any result; the user asked "i wonder if increasing the number of units will make the models have better readouts of features in general", then chose "a and b")

- **Why.**
  - At 3 mm, wider contrastive codes added nothing (stage 126), and ADNI's calibrated width levels off at about 17
    (stage 127).
  - The autoencoders have only ever been trained at 14 or 20 units. Their reconstructions are blurry, so their width
    may be what limits them.
  - Stage 157's post-hoc lead is that the 1 mm autoencoder drops the own part of lesion load. That is a 1 mm result,
    and this stage does not test it; it checks whether width matters at all before spending about 115 A100 hours on
    wide 1 mm training.
- **Part A, the autoencoders** (one Run:ai A100 job).
  - Stage 157's `train_ae.py` (d78e55d1917a), unchanged, on `bank_n4_96` with `--edge 96`.
  - `--units 64` and `--units 512`, seeds 42, 1 and 2: six autoencoders.
  - **Precondition C:** each view of each autoencoder stops on patience before the cap. A width whose seeds fail it
    is not read.
- **Part B, the readouts** (CPU, after A).
  - Contrastive at 2 mm: stage 131's 20-unit seeds and stage 150's 64- and 512-unit seeds (42, 1, 2).
  - Autoencoders: stage 157's 20-unit seeds and part A's 64- and 512-unit seeds.
  - The images' 64 PCA scores define readability.
  - The readout is stage 157 step 4's C3, unchanged in method: FreeSurfer's whole table (k = 0) and its own parts
    (k = 5, stage 139's construction), kernel R², training against held-out subjects, stage 139's resamples.
  - A measure is **readable** if the 2 mm image reads it at ≥ .10 in some view.
- **Rule W: does width help a model?**
  - Per model and width w, M_w = the mean over readable measures of the seeds' median R² (views averaged).
    ΔW = M_w − M_20, with a paired interval.
  - **Helps:** ΔW ≥ +.03 with its interval above 0. **No gain:** |ΔW| ≤ .01 with its interval within ±.03.
    **Hurts:** ΔW ≤ −.03 with its interval below 0. Otherwise unresolved.
  - Read for whole measures and own parts separately, at 64 and at 512.
- **Rule M: does width change the comparison?**
  - At each width, D_w = the autoencoder's median R² − the contrastive median R², over readable measures (stage 144's
    O2 statistic).
  - Verdict with O2's thresholds: reconstruction falls behind (≤ −.03, interval below 0), better (≥ +.03), no
    difference (|D| ≤ .01, within ±.03), or partly.
  - D_64 − D_20 and D_512 − D_20 are described.
- **Described:**
  - FreeSurfer's T1 hypointensity (ST128SV), whole and own part, at each width and for each model;
  - each wide code read through its top 20 principal components (does width help only through more dimensions?);
  - part A's training records.
- **Expectation** (written before any result; confidence low):
  - W for the contrastive code: no gain (as at 3 mm).
  - W for the autoencoder: helps at 64 on whole measures, unresolved on own parts.
  - M: no difference or partly at every width.
- **Run.** One Run:ai A100 job: part A, then part B. Only aggregates come back (`score.json`, the training records
  and the logs). It needs the user's OK, given by "let's do a and b".
- **Built, and submitted 10 Dec 17:07 as `burden-s175`** (Run:ai A100), under "let's do a and b". Files in
  `causal/stage175/`:
  - `width.py` (61d6c7b46408 as run on the cluster; ffd8cc89842d after its docstring's time was corrected from 17:20 to 17:05,
    with nothing else changed).
  - `test_width.py` (b1b226447968): 3 tests pass, on stand-ins.
    - Equal codes read "no gain" and "no difference".
    - A wider autoencoder that reads .06 better reads "helps" and "better", and the contrastive side "no gain".
    - Precondition C failing at one width stops that width's autoencoder verdicts, but not the contrastive ones.
  - `job_s175.sh` (c738230d387e as run; 0bf1fde146b9 after the same docstring fix); `submit_s175.sh` (af405159a5cd), whose
    checks all passed; `wait_s175.sh` (6185a7301c2e, log `causal/stage175/wait.log`).
  - Pinned: stage 157's `train_ae.py` (d78e55d1917a) and stage 144's modules.
- **10 Dec 19:29: resubmitted on any GPU node** (the user: "Resubmit on any GPU"). The 17:07 job never started:
  every Run:ai A100 was in use (three nodes full, one unschedulable) from 17:08.
  - It was deleted, and the same job (`job_s175.sh` c738230d387e and `width.py` 61d6c7b46408 on the cluster,
    unchanged) was resubmitted without `--node-type A100`, with an 8-core CPU request (limit 32).
  - Nothing else changed: no method, rule or code. `job_s175.sh` logs the GPU's name. The running `wait_s175.sh`
    watches the same log.
- **Read 10 Dec 21:11 (recorded 11 Dec 07:50).** Precondition C holds at 64 and 512 units.
  - **Whole measures (190 readable).**
    - Rule W: contrastive 64 unresolved (−.013), 512 hurts (−1.76); autoencoder 64 unresolved (+.024 [+.013, +.036],
      under the .03 threshold), 512 hurts (−1.01).
    - Rule M: 20 units no difference (−.000); 64 better (+.037 [+.011, +.066]); 512 better (+.75).
  - **Own parts (38 readable).**
    - Rule W: contrastive 64 unresolved (+.011), 512 hurts; autoencoder 64 **helps** (+.069 [+.052, +.083]), 512 hurts.
    - Rule M: 20 no difference (+.002); 64 better (+.061 [+.040, +.082]); 512 better (+.86).
  - **Described: the wide codes through their top 20 components.** Width buys nothing for either model.
    - Contrastive: 64 − 20 is −.031 (whole) and −.007 (own); 512 − 20 is −.037 and −.021.
    - Autoencoder: 64 − 20 is −.002 and +.010; 512 − 20 is −.003 and +.007.
  - **Described: ST128SV,** T1 | FLAIR, seeds 42/1/2.
    - Whole at 64: contrastive .33/.28/.24 | .45/.33/.36; autoencoder .23/.21/.30 | .33/.45/.29.
    - Own at 64: contrastive .11/.06/.03 | .25/.15/.20; autoencoder .03/−.01/.10 | .16/.25/.08.
- **The 512-unit verdicts are not readings of the codes: a readout defect (stage 177's).** `own_parts.read` uses
  stage 105's kernel, whose first stage is unpenalized least squares on the standardized code.
  - With 512 columns and 710 training subjects that stage overfits. Mean R² falls to −0.8 (autoencoder) and −1.6
    (contrastive), far below the same codes cut to 20 components. The 512 rows of W and M are therefore withdrawn.
  - The 64-unit rows are exposed to a smaller version of the same overfit. It is the same for both models in
    expectation, but not necessarily equal. The top-20 versions show no gain from width, so the autoencoder's
    64-unit gain lies outside its top 20 components or comes from the readout. The 64-unit rows are **provisional**
    until a re-read with stage 177's ridge-first readout K′ (not yet proposed as a run).
