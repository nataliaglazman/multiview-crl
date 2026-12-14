# Stage 179: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 179: on ADNI at 2 mm, do GEO16 parcel blocks trained with D80's settings (dense readout, per-parcel batches) read their regions' anatomy better than the parcels' own components? (training; rules written 10 Dec 20:38, before any of its code, before stage 172's verdicts and before any run; the user asked "does this help us read different features from different parcels, agnostically?", then "let's do both" to this stage and stage 178)

- **Why.**
  - Stage 172's D80 seed 166 holds all 57 synthetic entries at 40,000 and 80,000, g09's burden included. It is one
    seed; stage 172's five-seed rules are read on 11 Dec.
  - Stage 166's ADNI part (rule A166) was written on 8 Dec and never run, because its synthetic gate failed. It is
    the test of whether trained parcel blocks read real regional anatomy better than the parcels' fixed-voxel
    components.
- **Gate.** Submitted only if stage 172's L172 for D80 reads "yes" (4 or 5 of 5 runs pass), and with the user's OK.
  If L172 for D80 is unresolved or no, this stage returns to the user before anything runs.
- **The arm.** Stage 166's ADNI design with D80's settings. Every stage 166 choice not named here is kept:
  - stage 131's 2 mm bank (`adni/bank_n4_96`) and flags (`--t1key t1 --real --residual --jitter 3 --rotate 3`);
  - stage 156's GEO16 parcels (that job's `work/parcels.npz` on the cluster), with a margin of 10 on the padded
    96³ grid;
  - 8 units per parcel;
  - `--parcel-batches --readout dense`, the batches refreshed every 500 steps as in B80 and D80;
  - 40,000 steps, the step at which D80 seed 166 already held every entry, with records every 2,000 and the
    step-20,000 model kept;
  - seeds 42, 1 and 2 (stage 131's, so each run pairs with a whole-brain code).
  - The trainer is stage 172's `parcel_warm.py` (1c4cf0e35da4), unchanged. Its `--real` path is stage 166's and has
    not run with the dense readout.
- **Checks before any submission:**
  - the trainer's tests, as stage 172 ran them;
  - a short Run:ai smoke on ADNI (200 steps; itself needing the user's OK, since ADNI data stays on the cluster)
    giving the speed, the peak GPU memory and one export;
  - the per-parcel batches hold the training images on the GPU. If the 2 mm bank does not fit on a 40 GB A100, or a
    run would take over 24 hours, the stage returns to the user before the three runs, with options (parcels in
    groups, the bank in host memory, fewer steps) written here first.
- **Rule A179 (A166, unchanged): do the trained blocks read their parcels' anatomy better than the parcels'
  components?**
  - **Readout:** each FreeSurfer measure group's kernel R² from each parcel's block, with stage 156's readout and
    targets unchanged (GLOBAL, VENT, MTL, THICK, DGM, WMH, ASYM; acquisition-residualized as in stage 156). The
    lower view is taken, then the median over the three seeds.
  - **Baseline:** the same readout from the parcel's 64 components. The job recomputes stage 156's cached readout
    and stops unless it matches within .02.
  - **Entries:** the (parcel, group) pairs where the block or the components read ≥ .10.
  - **Verdict:** a median gain ≥ .05 with at least 2/3 of the entries gaining: **the trained parcels read their
    regions better than their fixed-voxel components**; a median gain ≤ −.05: **worse**; otherwise **no different**.
- **Described:**
  - the floors (each run's untrained export) and the step-20,000 model;
  - the whole 128-unit parcel code against the 2 mm whole-brain codes (C20, C32, C64; the widths differ, said
    wherever it is quoted);
  - **acquisition read from each block** (stage 148's one-hots), since a parcel's two-view content can be the
    scanner;
  - **stage 178's label-free map on the ADNI blocks**, with no truth. The blocks with own content and the exclusive
    pairs are named afterwards with stage 156's groups;
  - TwoNN widths and the training curves.
- **Expectation** (before any result; confidence low):
  - A179 better. D80's blocks read their parcels' content beyond the 64-component baseline on the synthetic bank
    (shares of u above 1).
  - The risks:
    - ADNI's parcels sit at slightly different anatomy in each subject, and the dense readout keeps position;
    - the scanner is shared by a session's T1 and FLAIR, so it is content to the loss and may take units from
      anatomy;
    - stage 165 found that the labels limit any image readout on some groups.
- **Run and data.** The work is the cluster smoke, then three Run:ai A100 jobs, then one CPU scoring job on the
  cluster, each with the user's OK. Per-subject exports stay on the cluster. Only aggregates come back, after the
  subject-ID check. Files go under `causal/stage179/`.
- **Amended 11 Dec 08:03, before any run: the trainer is stage 172's file with one guard removed.** Stage 172's
  `parcel_warm.py` (1c4cf0e35da4) refuses `--parcel-batches` with `--real` ("--parcel-batches is for the synthetic
  bank (stage 167)"), because stage 167 built per-parcel batches for the synthetic bank only.
  - Stage 179's copy, `causal/stage179/parcel_warm.py` (2086f2359961), differs from it only by those two lines.
  - Nothing in the per-parcel batch path uses the bank's kind: neighbours on each block's own code, seeded samplers,
    the device-held images. The synthetic-only parts (latents, the spreads, `evaluate`) are already behind the
    trainer's `if not a.real` / `if a.real` branches.
  - Checked before the cluster smoke: stage 172's tests against the copy, and a PC run on a fake bank with the ADNI 2
    mm bank's layout and shapes (`fake_bank.py`; no ADNI data) through `--real --parcel-batches --readout dense`,
    then its export. Its peak GPU memory, with a tiny bank, plus the real bank's 15.9 GB held on the GPU, estimates
    the A100's peak.
- **Checked 11 Dec 08:05–08:07, then the smoke submitted with the user's OK** ("sure", to building stage 179 and
  submitting its smoke).
  - `run_tests.sh` (`test.txt`): the copy differs from stage 172's file by exactly the guard's two lines.
    Stage 166's 13 trainer tests and stage 169's 6 pass against it. Stage 167's 8 run with 7 passing; the eighth is
    `test_parcel_batches_refuse_real_banks`, the removed guard's own test, which now fails as it must.
  - **The fake-bank PC check:** a bank with the 2 mm layout (96³ float16, image and residual, 64 training and 32
    validation subjects, 16 parcels; nothing from ADNI; `fake_bank.py`).
    - It ran `--real --parcel-batches --readout dense` for 20 steps on the 3090, through to DONE. The blocks'
      cross-view r on validation rose from .35–.44 at step 0 to .69–.82 at step 20.
    - Its real-data export wrote 128 units per split and view, with no IDs.
    - Peak torch memory was 15.1 GiB allocated and 15.6 reserved, with a 0.9 GB bank. The real bank (1,121 training
      subjects, image and residual per view, float32 on the device) adds 15.9 GB, so the estimate is about 30 GiB
      on a 40 GB A100.
  - **The smoke** (`job_smoke.sh`): seed 42, 200 steps, records every 100, `--keep-step 100`, the stage's flags,
    then one trained export. The run and export stay on the cluster. `wait_smoke.sh` copies back only the job's
    log, after a subject-ID check, and writes `smoke_summary.txt`.
  - Hashes: c974cbdfa600 job_smoke.sh;e5401dea9588 submit_smoke.sh;9b6d5c5ea769 wait_smoke.sh;161b4b54a8d1 run_tests.sh;6521deb53b5c fake_bank.py;
- **Built 11 Dec 08:39, before any run of the three seeds and before any result.**
  - **A179's readout, as built:** stage 156's `read_crop` gives each group's kernel R² for the raw measures and for
    their unique parts. Rule A166 did not say which; the code reads A179 on the **unique parts**, which is what stage
    156's step A used for the parcels' signatures. The raw reads are reported beside. The user was told this before
    any result and may ask for the raw reads instead.
  - **Scoring:**
    - `score179.py` runs on the cluster. It rebuilds stage 156's subject list with stage 156's own code
      (`subjects_156`, prepare()'s lines) and stops unless the rebuilt targets equal the cached `z` (atol 1e-9).
    - It recomputes stage 156's GEO16 step A from the cached inputs and stops unless every crop, view and group
      matches `GEO16.json` within .02. Then it reads each block.
    - Described: the floors and step 20,000; the whole 128-unit code against C20 on the cached rows; acquisition
      per block against the components'; TwoNN widths where available; stage 178's map (`block_map.py`, copied).
  - **Tests:** `test_score179.py` passed end to end on stand-ins (a fake stage 156 work folder over the fake bank's
    112 subjects, the fake run's export as one seed). It found no entries (the stand-ins are unrelated), so a second
    test on made-up reads checks A179's entries, gains and verdicts at their thresholds. Both are in
    `test_score179.log`.
  - **The three seeds:** `job.sh` trains each seed through `runai_warm.sh`, then writes its exports on the cluster
    (trained, at20000, untrained). `submit.sh` requires the smoke's `SMOKE DONE`, and `wait.sh` copies back only
    logs and each run's `report.json`, after a subject-ID check. The scoring job (`job_score.sh`,
    `submit_score.sh`) is CPU only. Each submission needs the user's OK.
  - Hashes: b906cf5e64f2 job.sh;832cbc8d7b46 submit.sh;159e7b90b9f7 wait.sh;79819b41b4bd score179.py;75bd14934598 block_map.py;7de180c45717 job_score.sh;c15619f157e0 submit_score.sh;04c7212200a4 test_score179.py;
- **Smoke read, 11 Dec 09:04 (`burden-s179-smoke`, ran about 08:47–09:00; `logs/stage179_smoke.log`,
  `smoke_summary.txt`).** Seed 42, 200 steps, exit 0.
  - **Speed:** 0.98 s/step (0.96–1.02), so a 40,000-step run takes about 11–12 hours with its 80 batch rebuilds,
    under the 24-hour line.
  - **Memory:** peak torch 31.5 GiB allocated (33.3 reserved), and 33.8 GiB on nvidia-smi: 84% of the 40 GB A100.
    It fits; the PC's estimate was about 30 GiB.
  - **Device bank:** the 1,121 training subjects held on the GPU, (1121, 2, 96, 96, 96) per view, filled in 60 s.
  - **Loss:** mean 11.43 at step 50, then 5.83, 4.11 and 3.21 at steps 100, 150 and 200.
  - **Export:** every bank subject's blocks (train 1,121, val 275, test 156; 128 units per view), kept on the
    cluster. The log copied back holds no subject ID.
  - Neither of the rules' stopping conditions applies (it fits in memory; a run is under 24 hours). The three seeds
    wait for the user's OK.
- **Submitted 11 Dec 09:10 (the user: "yes").** `DRY=1 submit.sh` passed every check: the smoke done, the code equal
  on both machines, the bank and GEO16 there, no stage 179 run yet. `submit.sh` copied `job.sh` (b906cf5e64f2), found
  `parcel_warm.py` already matching (2086f2359961), and created `burden-s179-s42`, `-s1` and `-s2`. `wait.sh` watches.
  Scoring (`submit_score.sh`) needs the user's OK after the nine exports exist.

**11 Dec 20:11 — seeds done.** All three seeds (42, 1, 2) reached 40,000 steps with no tracebacks, and each wrote its 3 exports on the cluster. The watcher copied back 13 aggregate files; none contains a subject ID. Val per-block cross-view r and top-1 at 40k are in the logs (described only; not a rule). Not yet scored: the scoring job (submit_score.sh) waits for the user's OK.

**11 Dec 20:13 — amendment to submit_score.sh, written before any scoring.** The dry run stopped on one check: stage156/region_adni.py differs between the machines. The cluster has the 8 Dec 11:17 copy (sha b17ff8214bdd). The PC has the 13:28 copy (9492dd5981db). The diff covers only two places: adni_score (an ANAT-only guard, line 818) and part D's ADNI verdicts/describe_d. score179.py calls neither; it uses bank_index, column_groups, items, load_work, lobe_codes, measure_row, read_crop, residualized, set_crops, step_a and unique_parts, which are identical in both copies. The check now accepts exactly the cluster's recorded checksum for region_adni.py. Every other module must still match the PC exactly. Nothing on the cluster's stage156 folder is changed. No rule changes.

**11 Dec 20:14 — scoring submitted, with the user's OK.** The dry run passed after the amendment above. I copied score179.py (79819b41b4bd), block_map.py (75bd14934598) and job_score.sh (7de180c45717) to the cluster, with checksums verified, and submitted burden-s179-score at 20:12 (CPU-only, 16–32 cores). wait_score.sh (new; PID in wait_score.pid) polls every 10 minutes. It copies back only score.json, rules.txt and the log, each checked for subject IDs.

**12 Dec 00:50 — A179: no different (7 entries; median gain +.028; 6 of 7 gaining).** Scoring ran 20:14–00:40 on `burden-s179-score`. It rebuilt stage 156's 1,019 subjects and targets exactly and recomputed its GEO16 step A within .02. The watcher copied back `score.json`, `rules.txt` and the log; none holds a subject ID. The job script ends after DONE.

The table gives unique parts, kernel R², lower view. Entries are the (parcel, group) pairs read at ≥ .10 by the block or the components. The gain is the median over seeds of the block's read, minus the components'.

| Entry | Block, seeds 42 / 1 / 2 | Components | Gain |
|---|---|---|---|
| g02 VENT | .136 / .133 / .129 | .182 | −.049 |
| g03 GLOBAL | .121 / .132 / .125 | .097 | +.028 |
| g05 GLOBAL | .109 / .121 / .114 | .094 | +.019 |
| g11 GLOBAL | .123 / .115 / .111 | .075 | +.040 |
| g13 GLOBAL | .105 / .095 / .102 | .073 | +.029 |
| g14 VENT | .227 / .200 / .225 | .186 | +.039 |
| g15 GLOBAL | .108 / .101 / .094 | .075 | +.026 |

- **A179, no different.** The median gain is +.028, under the .05 line, though 6 of 7 entries gain. The gains are small and steady over seeds (+.013 to +.048). The components read g02's VENT entry better in every seed (−.047 to −.054). Five of the seven entries are GLOBAL, so most of what the blocks read is whole-brain, not regional.
- **Described, not part of the rule:**
  - **Floors:** untrained blocks read the entries at a median of −.00. At step 20,000 the median is .12, as at 40,000.
  - **Raw measures:** 80 parcel–group pairs reach .10. The median gain is +.025, with 55 of 80 gaining (range −.30 to +.16).
  - **Scanner:** acquisition read from each block has a median of .03 (max .05), against .05 (max .11) from the components. The blocks carry no more scanner than the components.
  - **The whole 128-unit parcel code against C20** (unique parts, lower view; the widths differ, 128 against 20): VENT .32–.35 against .11–.15; GLOBAL .19 against .14–.15. MTL, THICK, DGM, WMH and ASYM are at most .05 for both.
  - **Widths:** TwoNN gives the 8-unit blocks a median of 8.8 (8.0–9.7), so the blocks fill their units.
  - **Stage 178's map on these blocks: not read.** The job used stage 178's count (`block_map.py`), which failed its toy (0 of 5), and its lists differ between seeds. The amount measure (A1) has not been run on ADNI; that needs its own stage, rules and the user's OK.
- **Expectation** (written before the run, confidence low): "better". It was not met.

**12 Dec 09:43 — note on reading A179's asymmetry entries (post hoc, found while writing stage 191's rules; no rule changes).** Stage 156's region-specific part of a column is that column minus what every other group's columns predict. ASYM's columns are (left − right)/(left + right) of the hippocampus (ST29SV, ST88SV, both in MTL) and of the lateral ventricle (ST37SV, ST96SV, both in VENT). So the other groups predict ASYM almost exactly, and its region-specific part is near zero by construction. That ASYM reads at most .03 from every block and every set of components says nothing about the images. The raw ASYM reads (about .35) are the meaningful ones. The other "blank" groups (MTL, THICK, DGM, WMH) are not built from other groups' columns.
