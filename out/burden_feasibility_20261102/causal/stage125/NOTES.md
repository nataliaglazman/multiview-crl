# Stage 125: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 6737–6849 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 125: on ADNI, does a reconstruction code carry more acquisition nuisance than the method's chart? (no training; rules written 4 Dec about 15:05, before its code ran and before any result; the user asked "why is this happening with the adni images? what can we do about it?", then said "sure" to this audit)

- **Why.** Stage 122 found that contrastive and reconstruction codes adjust for ADNI's anatomy equally well. The theory
  says they differ in nuisance: a contrastive code drops what is specific to one view, and a reconstruction code keeps
  whatever rebuilds its scan. The ADNI bank z-scores each scan inside its brain after N4, which removes each view's
  gain, offset and intensity field. The scanner and protocol are shared by a session's two views, so the contrastive
  objective may keep them as content. This audit measures both kinds of nuisance in both kinds of code. It tells
  whether ADNI has the condition under which the objectives should differ.
- **Representations,** per view:
  - the method's 14-unit chart (20-unit pick s42) and 11-unit chart (16-unit pick s2);
  - those picks' codes (20 and 16 units) and their untrained twins (stage 112's);
  - stage 120's 64³ autoencoder (14 units) and its untrained version;
  - the stage 115b follow-up's 16³ autoencoder and its untrained version.
  - The charts carry no subject IDs; their rows are their parents' (training, then validation and test), as stage
    112b read them.
- **Subjects:** stage 106's: the same-visit subjects (both views within 30 days, the table naming the same two scans),
  all splits.
- **Part N, the scanner** (stage 106's audit B, `adni_audit.py` as committed in 0965ed0, unchanged). Per code and
  view: the balanced accuracy of 5-fold logistic regression for site, the T1 and FLAIR protocol families, the ADNI4
  protocol, phase, field strength and diagnosis. The margin is that accuracy minus the 95th percentile of 100 label
  shuffles.
- **Part S, each view's own style.** Per scan, three statistics over its brain voxels:
  - noise: the SD of the scan minus its 3 × 3 × 3 local mean, inside the brain eroded by one voxel;
  - spread: the 95th minus the 5th percentile;
  - skewness.
  
  Per code and view, the 5-fold ridge R² of its own view's three statistics and of the other view's (stage 123's
  style test on real scans). The excess is own minus other, at the same statistic.
- **Rule N, scanner.** Per view, for site, the T1 protocol and the ADNI4 protocol (stage 106's B1 labels): margin(64³
  autoencoder) − margin(14-unit chart).
  - **At least .10 for at least 2 of the 3 labels in both views: the reconstruction code reads the scanner more.**
  - **Under .05 in absolute value for all 3 labels in both views: no difference.**
  - Otherwise unresolved. Stage 106's contrastive codes read margins of about .02–.09.
- **Rule S, a view's own style.** Per view, the largest excess over the three statistics: 64³ autoencoder − 14-unit
  chart.
  - **At least .10 in both views: the reconstruction code keeps more of each view's own style.**
  - **At most .03 in absolute value in both views: no difference.**
  - Otherwise unresolved.
- **Described only:** every representation in both parts; diagnosis; the 16³ autoencoder; the untrained versions (an
  untrained network reads intensity statistics directly); the own and other R² separately.
- **Expectation** (confidence low):
  - N: no difference. The scanner is shared by the views, and the z-scoring removed the global intensity that would
    carry it.
  - S: the reconstruction code keeps more of each view's own style, because its loss pays for the scan's texture and
    intensity distribution; at most a modest excess (.10–.30).
- **Run:** one CPU-only Run:ai job, `burden-s125-nuisance`, about 30 minutes. Only aggregates come back (`audit.json`,
  `summary.txt`), checked for subject IDs.
- **Files** (`causal/stage125/`): `nuisance.py` (imports a pinned copy of stage 106's `adni_audit.py`), `summary.py`,
  `job.sh`, `submit.sh`, `fetch.sh` and tests.
- **Ready, 4 Dec about 15:10; not submitted.** The header first said the rules were written "about 15:10"; they were
  written about 15:05, before any code ran (corrected 15:09).
  - `adni_audit.py` is stage 106's as committed in 0965ed0, unchanged (c9dd99300fd3).
  - `nuisance.py` a40e0127a372, `summary.py` 61cbe092ce14, `job.sh` d40bb50720f4.
  - `test_stage125.py` passes (4 tests) on toy subjects, through the real `audit_code` with fewer shuffles:
    - a chart's export carries its parent's IDs row for row;
    - the scan statistics behave;
    - no subject ID reaches the report;
    - the rules' thresholds behave as written.
  - In the toy, the noise level is shared by both views (it follows the site). The toy autoencoder reads its own
    view's noise at R² above .5 but no better than the other view's. So a session-shared nuisance shows as no excess,
    as rule S intends.
  - The user runs `submit.sh`.
- **Submitted by the user, 4 Dec about 15:18** (`fetch.sh`'s first line). `fetch.sh` writes `out/summary.txt` when
  the job is done.
- **Read 4 Dec 15:23** (`causal/stage125/out/summary.txt`, `audit.json`; the job ran 15:18–15:20). **Rule N is
  unresolved; rule S is unresolved.**
  - **It is an exact replica:** the two contrastive codes reproduce stage 106's 24 accuracies to 0.0000, on 1,412
    same-visit subjects.
  - **Rule N (margin over shuffles, 64³ autoencoder − 14-unit chart):** site +.06 / +.02, T1 protocol +.19 / +.17,
    ADNI4 protocol +.10 / +.06. Only one label reaches .10 in both views, so it is unresolved by the letter.
  - **Rule S (largest own-minus-other excess):** autoencoder .26 / .63, chart .19 / .52: difference +.07 / +.11,
    unresolved.
  - Described:
    - **The reconstruction codes read the acquisition protocol; the contrastive codes barely do.**
      - T1 protocol family: autoencoder .22 / .20 against the chart's .03 / .03.
      - ADNI phase: .20 / .16 against .09 / .09.
      - FLAIR protocol: .13 / .06 against .03 / .03.
      - The 16³ autoencoder is alike (T1 protocol .24 / .26). Untrained, the 64³ autoencoder reads almost none
        (≤ .03); the 16³ one reads some (.09 / .08). So reconstruction training puts the protocol in.
      - Site is small for every code (≤ .10).
    - **Each scan's own statistics are not pure style on real scans.** The contrastive codes read them strongly too:
      the chart reads FLAIR's spread at .65 (T1's .13), and its T1 code reads FLAIR's spread better than T1's own (.59
      against .12). FLAIR's intensity spread and skewness carry anatomy, such as lesion load and CSF, that the two
      modalities show differently. So this measure does not isolate style here.
    - Diagnosis: chart .08 / .10, autoencoder .05 / .05.
  - **Expectation** (N no difference; S a modest excess): N wrong; the autoencoder reads the protocol clearly more,
    though only one ruled label passes in both views. S right that the excess is modest (.07 / .11), but the measure
    turned out to carry anatomy.
  - **Reading.** On ADNI the nuisance difference the theory predicts exists, as acquisition protocol. A reconstruction
    code encodes which protocol made the scan, and the contrastive code largely does not. Stage 122 could not see this:
    its simulated treatment ignores the protocol, so the protocol cost nothing. A benchmark where treatment
    assignment depends on the protocol would test whether it matters for the causal estimates.
    - If the protocol is an instrument (it moves treatment but not outcome), adjusting for it inflates variance and
      amplifies residual bias, so the theory predicts the autoencoder pays.
    - If site also moves the outcome, it is a confounder, and should be adjusted for explicitly rather than through
      either code.
  - **Correction, 4 Dec about 17:15** (the user asked whether the summary of this read was right). The reading above
    goes further than the data:
    - The protocol is not per-view style. The two views share a session, so they share a scanner, and the autoencoder
      reads the T1 protocol from FLAIR as well (.20). Contrastive training predicts that the code keeps shared
      nuisance like this, not drops it. That the contrastive code does not read the protocol is a result about these
      preprocessed scans, not the theory's per-view style prediction.
    - "Drops" is the wrong verb. The untrained 64³ autoencoder and the contrastive twins also read about none of it
      (≤ .03; the untrained 16³ autoencoder .09 / .08). Reconstruction training puts the protocol in (+.21 / +.17 at 64³,
      +.15 / +.18 at 16³); contrastive training adds little (+.01 to +.05 over its twin; figures fixed 6 Dec about 20:40,
      they first read .03–.05).
    - Rule N is unresolved by the letter: only the T1 protocol reaches .10 in both views.
    - Whether the protocol matters causally is untested. Stage 128's protocol path could not be read (calibration .95).
    - Per-view style on ADNI is unmeasured. The one measure (rule S) carries anatomy, and both codes score high on it
      (.26 / .63 against .19 / .52). So "preprocessing strips most per-view style" is a hypothesis. By construction,
      N4 and z-scoring remove the bias field and each scan's global scale and offset. How much per-view style remains
      after that has not been measured.

