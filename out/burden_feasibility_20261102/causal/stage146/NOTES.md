# Stage 146: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 9159–9256 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 146: does the contrastive-only content carry prognosis, tau PET and CSF, finer cognition, or person traits? (no training; rules written 7 Dec about 12:49, before its code ran and before any result; the user asked "is there anything else in the adni datasets that we could use to test for association/causal links with the 'leftover' parts?", then said "yes let's do this" to rules for the four tests on tables already in their ADNI folder)

- **Why.**
  - Stage 141: the autoencoders cannot predict 10–14% of the 20-unit codes' reproducible content.
  - Stage 143: that content is diffuse, not nuisance, and FreeSurfer reads it only weakly.
  - Stage 142: it adds nothing on average to MMSE, the plasma markers, diagnosis or age, with hints on diagnosis and
    MMSE.
  - The user's folder (`~/projects/siemens/data_adni/`) holds tables no stage has used: longitudinal diagnosis, CDR,
    ADAS-Cog, FAQ, CSF, tau PET, the neuropsychological battery, MoCA, GDS, and demographic fields beyond those
    stage 112b read.
- **The statistic:** stage 142's ΔR², through its pinned `base_and_added`.
  - The base is both autoencoders' codes side by side (64³ and 16³, 28 units): the base stage 143 built the content
    against.
  - The added code is seed 42's 20-unit code (stage 131's 3 mm export, the method's pick).
  - Fitted on the training split, read on validation and test, the views averaged.
  - 1,000 resamples of the held-out subjects, drawn once over all of them and shared by every target.
  - A target is readable with at least 50 training and 20 held-out subjects.
- **The four families and their targets** (each subject's T1 date from stage 105's scan table, the bank's main
  same-visit subjects; negative codes are missing):
  - **Prognosis**, for subjects whose diagnosis nearest the T1 (within 180 days) is CN or MCI:
    - the CDR-SB slope per year: least squares over the visits from 90 days before the T1 to 3 years after, at
      least two of them at least a year apart;
    - the ADAS-Cog 13 slope per year, by the same rule;
    - conversion within 3 years: 1 if a later diagnosis in that time is worse than the baseline one; 0 if none is and
      the last diagnosis is at least 2 years after the T1; otherwise left out.
  - **Tau PET and CSF**, the value nearest the T1 within 365 days:
    - tau PET, flortaucipir with qc_flag 2 only (the other tracers' SUVRs differ in scale): log meta-temporal SUVR,
      log entorhinal SUVR;
    - CSF: log Aβ42, log p-tau, log t-tau, and log p-tau/Aβ42. Aβ40 is missing in most rows, so Aβ42/40 is described
      only.
  - **Neuropsychology**, the value nearest the T1 within 180 days: ADAS-Cog 13, CDR-SB, FAQ, MoCA, RAVLT immediate
    (trials 1–5 summed), RAVLT delayed, logical memory delayed, animal fluency, log Trails B time, GDS.
  - **Traits**, each subject's last valid row: left-handed (PTHAND 2 against 1), Hispanic (PTETHCAT 1 against 2),
    and not White (PTRACCAT 1–4 or 6 against 5; 7 is missing).
- **Rule A, per family.** F̄ is the family's mean ΔR² over its readable targets.
  - Four families are read, so the rule uses 98.75% intervals (.05 / 4).
  - **Adds** if F̄ ≥ +.02 with its interval above 0.
  - **Adds nothing** if |F̄| ≤ .01 with its interval within ±.02.
  - Otherwise partly. A family with fewer than two readable targets is unreadable.
  - **The reading:** the content carries a family's information only if that family "adds".
- **Replica:** stage 142's ΔR²(seed 42 | 64³) for MMSE and diagnosis, both views, within .005, from the same run
  with the 64³ autoencoder alone as the base. Otherwise nothing is read.
- **Described:**
  - each target's ΔR² with its 95% interval, the reverse (the autoencoders added to the code), each code's own R²
    and the subjects per target;
  - Aβ42/40 on its subjects;
  - stage 143's three directions of the content per view, read from each family's targets together (ridge over five
    folds, as stage 143).
- **Expectation** (written before any result; confidence low):
  - Every family adds nothing or is partly, with F̄ within ±.01, as stage 142 found for MMSE, plasma and diagnosis.
  - Neuropsychology may lean positive (+.01 to +.02), following stage 142's MMSE and diagnosis hints.
  - Prognosis and the traits are near 0.
  - The replica is exact.
- **Run.**
  - The tables are per subject and sit on the PC. Copying them to the cluster's `adni/stage146/tables/` needs the
    user's OK, as UCSFFSX7 needed it in stage 138; they stay there.
  - Then one CPU-only Run:ai job (`burden-s146`). Only `score.json` (aggregates) comes back, checked for subject IDs.
- **Ready 7 Dec about 12:53. The tables were copied and the job submitted 7 Dec at 12:56 as `burden-s146`**, after
  the user said "yes". Every check passed. The thirteen code copies and the ten tables match the PC's, the tables
  now in `adni/stage146/tables/`, where they stay. Files in `causal/stage146/`:
  - `more_labels.py` (d340517cffae): the targets from the user's tables, the statistic (stage 142's
    `base_and_added` with both autoencoders as the base), rule A with 98.75% intervals, the replica and the
    association with stage 143's directions. It imports pinned copies of stages 139–143's modules.
  - `test_more_labels.py` (e0233783f961): 5 tests pass.
    - Values, missing codes, slopes (the 3-year window and the 1-year span) and conversion (censoring, baseline
      dementia, no diagnosis near the scan).
    - Each row rule: RAVLT immediate, tau tracer and QC, ratios.
    - Every target from stand-in tables in the user's column layout.
    - A code holding more adds and an equal one does not; families with one target are unreadable.
    - The rules and the replica, and nothing read when the replica fails.
  - `job_s146.sh` (3138f58c704e), `submit_s146.sh` (56c577d1b611; it copies the ten tables, checksummed, into
    `adni/stage146/tables/`), `wait_s146.sh` (93c3e56f7a4b).
- **Value codes fixed before any result** (counts only, read on the PC):
  - tau PET qc_flag is 2 in 1,958 rows, with −1, 1, −2 and 0 in the rest; the tracer is FTP in 2,171, MK6240 in
    103 and PI2620 in 53;
  - CSF Aβ40 is blank in 2,240 of 3,173 rows;
  - DIAGNOSIS is 1, 2 or 3; PTHAND 1 or 2 (−4 missing); PTETHCAT 1 or 2 (3 and −4 missing); PTRACCAT 5 White,
    4, 2, 6 and 1 other (7 and −4 missing).

- **Read 7 Dec about 13:03.** The job ran 12:56–13:00. `score.json`, `rules.txt` and `rules.json` are in
  `causal/stage146/`. **Rule A: no family adds. All four are partly, every mean at or below 0.** The replica is exact
  (4 of 4).
  - Family means with their 98.75% intervals:
    - prognosis −.097 [−.322, +.016] (CDR-SB and ADAS13 slopes and conversion; only 238–369 subjects, noisy);
    - tau PET and CSF −.060 [−.167, +.032];
    - neuropsychology −.015 [−.042, +.007];
    - traits −.031 [−.052, −.011].
  - No target has the code adding with an interval above 0. The largest points are CSF Aβ42 +.059 [−.079, +.197]
    and ADAS13 +.013.
  - The reverse is mostly near 0, with one exception: the autoencoders add +.117 [+.068, +.164] to the code for
    "not White". They read it at R² .33 against the code's .20.
  - Stage 143's directions are read by no family (R² ≤ .07).
  - **Expectation** (adds nothing or partly, within ±.01): the verdict right, but the means were more negative than I
    expected. Neuropsychology did not lean positive.
  - **Reading.** The contrastive-only content carries no prognosis, tau, CSF, cognition or person traits beyond the
    autoencoders. With stages 138–143, no available ADNI label sees it. The autoencoders' extra reading of ancestry
    may be head shape or site.

