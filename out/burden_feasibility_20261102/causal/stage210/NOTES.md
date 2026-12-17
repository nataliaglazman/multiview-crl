### Stage 210: the 1 mm contrastive code at 64 units (training; rules written 14 Dec about 14:40, before this stage's scripts exist or any of its runs; the user said "let's start training a wider contrastive model", then chose 64 units and "three seeds but split across jobs", multiview-crl-e0)

- **Why.**
  - Stages 207–209 compared 1 mm with 2 mm codes, and the codes with FreeSurfer's table and the ASHS subfields, at 20
    units only.
  - Width changes what the codes read. At 2 mm the autoencoder reads more of FreeSurfer's table at 64 and 512 units
    (stages 181, 185, 187). At 1 mm the 64-unit autoencoder holds the lesion's own part that the 20-unit one dropped
    (stage 180).
  - 20 numbers for a whole brain may simply have no room for fine anatomy, whatever the resolution.
  - 64-unit codes already exist for the 2 mm contrastive code (stage 150), the 2 mm autoencoder (stage 175) and the
    1 mm autoencoder (stage 180). The 1 mm contrastive code at 64 units is the missing one; stage 180 said "matched
    width at 1 mm is untested".
- **The arm:** stage 157 step 3's 1 mm recipe unchanged (`--pool tail --t1key t1 --real --residual --jitter 6
  --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 1 --code-batches 500 --code-neighbours
  31 --resume`, 20,000 steps, an evaluation every 2,000, the bank `adni/bank_n4_192`), with one change:
  `--content-units 64` instead of 20.
  - This is the same change stage 150 made at 2 mm.
  - Run names `adni_n4_192_codebatch_predict1_c64_20k_j6_s{seed}`; seeds 42, 1 and 2.
- **Where and how** (stage 157's CREATE route, reused):
  - **CREATE HPC,** partition `biomed_a100_gpu`, constraint `a100_80g`, one GPU, 8 CPUs, 128 GB. Stage 157 found the
    1 mm recipe needs about 57 GiB of GPU memory, more than Run:ai's 40 GB cards hold.
  - **Stage folder and code:** stage 157's (`/scratch/users/k24058220/stage157/root`), checked read-only at 14:30
    and intact.
    - The 1 mm bank: 15 arrays, 82 GB, dated 8 Dec.
    - `warm157.py` 315be72dabe4 (the cluster's tracked `warm.py` 69506dc92387 plus `--resume`; stage 157's resume
      test) and `stage90/adni_width.py` 04369a9e05ec for the export.
    - `code_audit.py` c969414df558 and `reference/flags.txt` a23eea8a2191.
    - Python from `multiview-env`, and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (stage 157's smoke run
      passed with it: 57.4 of 80 GiB).
  - **"Split across jobs":** each seed is its own chain of three 48-hour jobs (`--dependency=afterany`). Each link
    resumes the run from its last evaluation, or exports a finished run. Stage 157's seeds took about 38 hours, so
    one link should suffice; the others cover preemption or a bad node.
  - **No smoke run.** Width changes only the code head, a few small matrices. The first link's step-0 evaluation shows
    within minutes whether the run fits; the watcher reports it.
  - **Export:** `adni_width.py export` on CREATE, as stage 157's. Each export (per-subject codes) is streamed to
    Run:ai's `adni/stage210/exports/` through the PC (nothing written on the PC), and its sha256 is compared on both
    sides. Each run's log comes to the PC only after the subject-ID check.
- **Gates:**
  - **R (the run):** a seed counts when its log says DONE at step 20,000 and its export exists. Its export must hold
    the 1 mm bank's subjects in the 20-unit exports' order (checked on Run:ai when it is next read).
  - **T (enough seeds):** a later comparison reads this code only with at least two seeds.
- **Described when the runs end:**
  - each seed's step-20,000 line (cross-view top-1 on training and held-out subjects, held-out loss);
  - seconds per step;
  - the links used;
  - the peak GPU memory, if the log shows it.
- **What comes next (not part of this stage):** stage 209's test at 64 units, and stage 207's 1 mm-against-2 mm
  comparison at 64 units:
  - 1 mm c64 against 2 mm c64 (stage 150);
  - the 64-unit autoencoders: 1 mm (stage 180) and 2 mm (stage 175).
  - Each gets its own rules before it runs, with the user's OK.
- **Expectation (before results), low confidence:**
  - the runs finish in about 38 hours each, with training top-1 near 1.0 (stage 157's 20-unit seeds reached held-out
    top-1 .96–.97);
  - nothing else is predicted here.
- **Built (14 Dec 14:38, multiview-crl-e0).**
  - `job_s210.sh` is stage 157's `job_s157c.sh` without the smoke branch, with these changes:
    - `--content-units 64` and the c64 run names;
    - an nvidia-smi sampler every 30 s for the peak memory;
    - a finished, exported run is not exported again.
  - `slurm_s210.sh` is stage 157's sbatch file with the names changed.
  - `submit_s210.sh` makes read-only checks: CREATE's login; the bank's 15 arrays at stage 157's sizes; the pinned
    code at stage 157's checksums; multiview-env; no stage 210 job queued; no output for these runs; Run:ai's login.
  - `wait_s210.sh` is stage 157's seed watcher with the names changed and the queue state added.
  - The dry run passed every check and printed the nine submissions.
- **Submitted (14 Dec 14:39, multiview-crl-e0)**, after the user's "let's start training a wider contrastive model"
  and their choices.
  - The checks passed again; `job_s210.sh` and `slurm_s210.sh` were copied into the stage folder's `stage210/`
    (checksums compared).
  - CREATE jobs:
    - seed 42: 39302594, 39302595, 39302596;
    - seed 1: 39302597, 39302598, 39302599;
    - seed 2: 39302600, 39302601, 39302602.
    - Each chain is linked by `afterany`.
  - `wait_s210.sh` (PID in `wait.pid`) polls every 10 minutes and streams each export to Run:ai.
- **Started (recorded 14 Dec 23:40, multiview-crl-e0; read-only on CREATE).**
  - All three first links run on arc-hpc-comp202, one A100 80GB PCIe each: seed 42 from 20:44, seed 1 from 20:51, seed 2 from 20:59. Slurm had estimated starts of 15, 17 and 19 Dec.
  - The logs say `code units 64`. Each GPU holds a steady 58,803 MiB of 81,920; the samples are one GPU per file. That is stage 157's 57.4 GiB, so the wider head adds nothing visible.
  - Step-0 evaluation, untrained: held-out top-1 .127 / .125 / .162 (training .160 / .147 / .218).
  - At 23:40 the seeds were at steps 1,550 / 1,450 / 1,550, at 5.67–6.01 s per step. That is about 31–33 hours of training plus evaluations, inside one 48-hour link.
- **Seeds 42 and 2 done (recorded 16 Dec 07:16, multiview-crl-e0).** `wait_s210.sh` streamed each export to Run:ai's `adni/stage210/exports/` with matching sha256: seed 42 at 06:53 (62a7462e1162) and seed 2 at 07:14 (6a056b98c51f). Their run logs and GPU samples passed the subject-ID check and are in `out/logs/`.
  - Step-20,000 line, held-out top-1 (training): seed 42 .825 (.998), held-out loss 1.234; seed 2 .918 (1.000), loss .559. Effective rank T1 25.7 / 26.0. Stage 157's 20-unit seeds ended at .93–.96.
  - About 6.0 s per step at the end. One link each (no resume); the first link ran from 20:44 and 20:59 on 14 Dec, about 34 hours to export.
  - Peak GPU memory 58,805 MiB of 81,920.
  - Gate R: both say DONE at step 20,000 and their exports exist. The subject order against the 20-unit exports is checked on Run:ai when the code is next read.
  - At 07:13, seed 1 was at step 18,650 (6.56 s per step), so it should export around 10:00.
- **Seed 1 done; all three seeds exported (recorded 16 Dec 11:33, multiview-crl-e0).**
  - Seed 1 exported at 09:54 (81a76ce5dc64, sha256 matched on Run:ai). Step-20,000 held-out top-1 .876 (training 1.000), held-out loss .847, effective rank T1 28.2. About 6.5 s per step at the end, one link (20:50 on 14 Dec to 09:48 on 16 Dec, 37 h), peak 58,805 MiB.
  - The three seeds' held-out top-1 is .825 / .876 / .918, against stage 157's 20-unit .93–.96.
  - Every spare link ran at about 11:16–11:19, found the run finished and exported, and ended in seconds (`sacct`: all nine COMPLETED). Nothing is left in CREATE's queue, and `wait_s210.sh` has finished ("seeds: 42 exported; 1 exported; 2 exported").
  - Gate R: all three pass, pending the subject-order check on Run:ai when the code is first read. Gate T is met with three seeds.
