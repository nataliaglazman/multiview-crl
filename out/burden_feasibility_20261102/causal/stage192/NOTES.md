### Stage 192: stages 177 and 181's 1 mm readings with all three contrastive seeds (no training; rules written 12 Dec about 22:07, before this stage's code exists or any of its results; the user said "Let's do 1 and 2", multiview-crl-e0)

- **Why.**
  - Two 1 mm numbers in the paper's claim list rest on two 1 mm contrastive seeds (1 and 2). Stage 157 trained
    seed 42 at 1 mm only later.
    - CLAIMS A4: stage 177's 1 mm WMH lead (UC Davis lesion volume) over an autoencoder given both scans, Δ +.061
      [+.019, +.102] (described, provisional).
    - CLAIMS A3e: stage 181's 1 mm both-scan code-to-code gap, G .069 [.063, .075] (same view .130; described,
      provisional).
  - A4 says "Stage 157's three-seed 1 mm reading will decide whether A4 needs rewording". Stage 157 compared 1 mm
    with 2 mm codes. The comparisons A4 and A3e quote are stage 177's and stage 181's, so those are what need seed 42.
  - Stage 157's three-seed rerun (12 Dec, read 16:43) exported seed 42's 1 mm code to `adni/stage157/exports/`. Both
    scorers take every 1 mm seed exported there (`new_labels.representations`), so rerunning them unchanged gives the
    three-seed readings.
  - **Known before these rules:**
    - stage 157's three-seed reading: seed 42 at 1 mm reads FreeSurfer's T1 hypointensity at .38, against .37 at
      2 mm, so the 1 mm lead over 2 mm shrank from +.113 to +.080 in T1 (not apart);
    - stage 177's per-seed 1 mm values with both views: seed 1 .400, seed 2 .292; the 1 mm autoencoders .285, .301,
      .258 (median .285).
    - Nothing about seed 42 on UC Davis WMH or on the code-to-code gap.
- **Design.** One CPU job runs both scorers with every input unchanged:
  - stage 177's `verify.py score` (amendment A1's command) into `adni/stage192/v177/score.json`;
  - stage 181's `recross.py score` into `adni/stage192/r181/score.json`.
  - The code is the cluster's `stage177/` and `stage181/` copies, checked against the PC's by sha256 before
    submitting. Nothing of stages 177 and 181 is overwritten.
  - With seed 42 present, every 1 mm reading takes three contrastive seeds.
  - Stage 177's V2 takes the median R² over the contrastive seeds against the median over the autoencoder seeds. With
    three seeds the contrastive median is the middle seed, not the mean of two.
  - Stage 181's stage-157 design uses every exported 1 mm seed as a target at both resolutions (`targets = one_mm`).
    So its 2 mm gap also moves from two targets to three (described).
- **Gates.**
  - **Seeds:** both reports list 1 mm contrastive seeds [42, 1, 2]. Seeds 1 and 2's 1 mm exports must be the files
    stages 177 and 181 read: sha256 20271d2dbd85 and 6b5c8d7e350d, as `wait_s157c.sh` recorded them. Seed 42's must
    be c7ad31f66026, the file stage 157's rerun read. Otherwise not read.
  - **Replica:** every number that does not involve the 1 mm contrastive seeds must equal stage 177's (A1) or stage
    181's within .001. Otherwise not read.
    - stage 177: V2 at 2 mm (every variant, both models, check S); the 1 mm autoencoders' per-seed values.
    - stage 181: part A's stage 154 design (G, held-out G); part B (M, ΔW and D, whole and own parts).
- **Rule C1 (A4's sentence).** Stage 177's rule C, unchanged, at 1 mm with three seeds.
  - **Confirmed:** with both views, Δ ≥ .05 with its interval above 0; and in each of the linear, fold-repeat,
    held-out and same-visit variants, Δ > 0 with its interval above 0 in both views.
  - **Not confirmed:** the both-view interval includes 0 or lies below it.
  - **Partly:** otherwise.
  - **Not read:** check S fails for any 1 mm code.
- **Rule G1 (A3e's sentence).** Stage 181's thresholds (rule V′, unchanged) on the 1 mm both-scan gap, now with
  three targets. The predictor is the seed-42 1 mm autoencoder, as before.
  - **Survives:** G_both ≥ .05 with its interval above 0, and at least half of the same-view G.
  - **Per scan only:** G_both ≤ .02 with its upper bound ≤ .05.
  - **Partly:** otherwise.
  - **Not read:** check S fails.
- **Either way, the three-seed readings replace the provisional two-seed values** in HANDOFF, and in CLAIMS A4 and
  A3e once the user approves the edit.
- **Described:** everything else both scorers report, beside the two-seed values. That includes V1's X′ (diagnosis)
  and V3 (the lesion lead) at 1 mm, V4, the 2 mm three-target gap, held-out versions and per-seed values.
- **Expectations (before results).**
  - C1: partly or not confirmed. In stage 157, seed 42's 1 mm code read the hypointensity no better than its 2 mm
    code. If it reads UC Davis WMH like seed 2, the middle seed's lead over the autoencoders is near +.01.
  - G1: survives. The gap has held across resolutions and readouts (2 mm .082, 1 mm .069).
- **Built and submitted (12 Dec 22:16, multiview-crl-e0).** `read192.py` reads the gates and rules on the PC; its 9 tests pass on stages 177 (A1) and 181's own reports, which reproduce their recorded verdicts (C not confirmed at 2 mm, confirmed by the formula at 1 mm; V′ survives). The dry run's checks passed: the cluster's `stage177/` and `stage181/` modules match the PC's, every input is there, and the three 1 mm exports match stage 157's checksums. `burden-s192` (CPU) was submitted at 22:16; `wait_s192.sh` (PID 3297646, `wait.pid`) copies back the aggregates and reads the rules.
- **Read (12 Dec 23:18–23:20, multiview-crl-e0).** The job ran 22:16–23:17: stage 177's scorer 22:16–22:52, stage
  181's 22:52–23:17. Files: `rules.txt`, `rules.json`, `out/` (both score.json files, inputs.txt, and stages 177 and
  181's own rules on the rerun), `logs/`.
  - **Gates pass.**
    - Seeds: both scorers used 1 mm seeds [42, 1, 2], and the three exports match stage 157's checksums.
    - Replica: every number that does not involve the 1 mm contrastive seeds is unchanged. The largest gap over 593
      numbers is 3.9e-15.
  - **C1 (A4's sentence): NOT CONFIRMED.**
    - Both views at 1 mm: contrastive .307 (the middle seed) against the autoencoders' .285, Δ +.022 [−.017, +.069].
      With two seeds it was +.061 [+.019, +.102].
    - Per seed (42/1/2): contrastive .307/.400/.292; autoencoders .285/.301/.258. Seed 42 sits between seeds 1 and
      2, near seed 2.
    - Per view the contrastive code still leads in every variant, +.11 to +.17, every interval above 0 (two seeds:
      +.16 to +.20).
    - So at 1 mm, as at 2 mm (stage 177), the per-view WMH lead is the one-scan confound. Given both scans, the
      autoencoder reads WMH about as well.
  - **G1 (A3e's sentence): PARTLY.**
    - The 1 mm gap with both scans is .062 [.058, .069], against .131 with the same view (held-out alone .072).
    - That is above .05 with its interval above 0, but just under half of its same-view gap (.0655 needed), so not
      "survives". With two targets it was .069 against .130, which survives.
    - Giving the autoencoder both scans removes 53% of the 1 mm gap.
  - **Described:**
    - **The 2 mm gap with three targets:** .073 [.067, .080] (same view .125; held-out .082), against .082 with two.
      By the same thresholds it would survive.
    - **Stage 177's own rules on the rerun:**
      - X′ CN/AD at 1 mm reads +.036 [+.007, +.072] (two seeds +.040), still "contrastive classifies better" by the
        cell rule. The SVM (+.019 [−.019, +.051]) and the held-out subjects (+.044 [−.021, +.103]) do not support it,
        so stage 177's reading, that on diagnosis the objectives are level, stands.
      - V3: seed 42 at 1 mm reads FreeSurfer's T1 hypointensity at .377 | .389.
      - V4's replica holds.
  - **Expectations:** C1 "partly or not confirmed": not confirmed, as expected. G1 "survives": partly, wrong by a
    small margin (.062 against the .0655 needed).
  - **What this changes in the claim list** (proposed to the user, not edited):
    - **A4:** the 1 mm exception is withdrawn. FLAIR lesion volume is no longer a measured factor one objective keeps
      better, at either resolution, so A4's negative result stands without stage 173's exception.
    - **A3e:** the 1 mm both-scan gap becomes .062 [.058, .069] with three seeds, partly by stage 181's thresholds.
      The 2 mm value stays .082 (two targets; .073 with three).
