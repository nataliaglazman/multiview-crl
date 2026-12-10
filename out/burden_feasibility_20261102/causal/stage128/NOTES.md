# Stage 128: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 6974–7051 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 128: when treatment assignment also depends on the acquisition protocol, does adjusting for a reconstruction code cost more than adjusting for the method's chart? (no training; rules written 4 Dec about 15:30, before its code ran and before any result; the user said "sure let's do that" to a benchmark where treatment depends on the protocol)

- **Why.** Stage 125 found that the reconstruction codes encode the acquisition protocol (T1 protocol family: margin
  .22 / .20) and the method's chart barely does (.03 / .03). In stage 122 that cost nothing, because its simulated
  treatment ignored the protocol. If the protocol moves treatment but not the outcome, it is an instrument. Adjusting
  for an instrument inflates variance, and it amplifies whatever confounding the adjustment set leaves (Z-bias). The
  theory predicts that the code carrying the protocol pays.
- **Design:** stage 112b's benchmark, unchanged, plus one task. The code is stage 122's: `adni_confounding.py`
  (9f8a919) and `adni_anchors.py` (0965ed0), with `confounding_ae.py` adding the autoencoders' sets. The protocol
  labels come from stage 106's `adni_audit.subjects` (0965ed0), all pinned.
  - **Task P:** G's image score S (general anatomy) and covariate score C, with the same signs and the same random
    draws as G at each seed. Treatment's propensity adds the protocol score Q: .1 + .8 × logistic(S + C + Q). The
    outcome is G's, S + C + treatment + noise, so Q does not enter it.
  - **Q** is a seeded-sign, equal-weight sum of the standardized one-hot T1 protocol family (stage 106's six
    commonest; the rest, and subjects without a label, pooled), restandardized.
  - **Added adjustment sets:** W + the protocol one-hot (W+P), which calibrates the instrument's effect, and the
    anchors + protocol (described). Each set is read in every task.
- **The comparison:** the method's 14-unit chart (`20/chart`) against stage 120's 64³ autoencoder (`ae64/code`).
  Held-out subjects, rbf learner. The share removed is 1 − bias / bias of W alone, within each task.
- **Calibration** (a precondition, not a rule): in task P, W+P's bias must be at least 1.10 times W's (the instrument
  amplifies here), and the anchors must remove at least .80 of P's confounding. If either fails, the rule is
  unreadable: a design failure.
- **Rule P.** Per view, the difference in differences:
  Δ = [share_P(chart) − share_P(autoencoder)] − [share_G(chart) − share_G(autoencoder)].
  It is paired: P and G share every draw but Q.
  - **Δ ≥ .10 in both views: the protocol path costs the reconstruction code.**
  - **|Δ| ≤ .05 in both views: no cost.**
  - Otherwise unresolved.
- **Described only:**
  - every set's share, bias, spread over seeds and coverage, in every task (held-out and all subjects; rbf and
    linear);
  - W+P and anchors+P against W and the anchors;
  - the 16³ autoencoder, the contrastive codes, the twins and the image's PCA scores in task P against G;
  - each set's spread over seeds in P against G (the variance cost).
- **Expectation** (confidence low):
  - Calibration holds: W+P's bias is about 1.2–1.4 times W's.
  - Rule P is unresolved, leaning towards a cost (Δ about .05–.15). The autoencoder reads the protocol only partly
    (balanced accuracy .2 above the shuffles), so it carries only part of W+P's amplification. Its spread over seeds
    rises more from G to P than the chart's.
- **Run:** one CPU-only Run:ai job, `burden-s128-protocol`, minutes. Only `score.json` comes back, checked for
  subject IDs.
- **Files** (`causal/stage128/`): `protocol_path.py`, `summary.py`, `job.sh`, `submit.sh`, `fetch.sh`, tests and the
  pinned copies.
- **Ready, 4 Dec about 15:32; not submitted.**
  - Pinned: `adni_confounding.py` d63605f56b51 (9f8a919), `adni_anchors.py` da8b2c4ebbc8 (0965ed0), `adni_audit.py`
    c9dd99300fd3 (0965ed0), `confounding_ae.py` 3f94cfd0fb43 (stage 122's).
  - New: `protocol_path.py` 565c538207b0, `summary.py` f5e74d8ec51b, `job.sh` e45631d8b812, `submit.sh`
    4a24e8186b72, `fetch.sh` f174f4a42005.
  - `test_stage128.py` passes (4 tests) on stage 122's toy with protocol labels:
    - the 24 sets, including W+P and anchors+P, are read in G and P;
    - with Q at zero, task P's treatment and outcome are G's, draw for draw, and Q moves treatment only;
    - Q is a standardized score, and unlabelled subjects are pooled;
    - the rule's thresholds behave as written.
  - The submit script was derived from stage 122's. One copy line still pointed at the cluster's `stage122/`; it was
    fixed before anything ran.
  - The user runs `submit.sh`.
- **Submitted by the user about 15:33; read 15:38** (`causal/stage128/out/summary.txt`; the job ran 15:33–15:35).
  **The calibration fails, so rule P is unreadable: a design failure.**
  - **Calibration:** in task P, W+P's bias is 0.95 times W's (.443 against .466), not the 1.10 needed. Adjusting for
    the protocol explicitly does not amplify the bias in this design at this size. The anchors remove 1.30 (that part
    holds).
  - **The protocol classes** are unbalanced. Two hold most subjects (479 and 512), with 380 pooled and four small
    classes (42–50).
  - Described, and not a verdict:
    - Δ would have been +.16 / +.07. The autoencoder's share falls from G to P (.47 → .40, .44 → .41) and the chart's
      rises (.25 → .34, .49 → .52), the predicted direction.
    - The noise is of the same size: the 20-unit twin swings from −.12 in G to 1.05 in P. Over 20 seeds the held-out
      biases' standard errors are about .04–.09, and up to .3 for the image's PCA scores.
    - W+P removes .04 of G's confounding and .05 of P's, so the protocol is not a clean instrument: it tracks a
      little anatomy. Its amplification and its partial adjustment may cancel.
    - The image's PCA scores fall most from G to P (.78 / .89 → .37 / .31), but their spread over seeds is the
      largest (sd 1.1–1.5).
  - **Expectation** (calibration 1.2–1.4; P unresolved, leaning towards a cost): the calibration was wrong.
  - **Reading.** At 226 held-out subjects, protocol-driven treatment produces no instrument bias that this benchmark
    can measure, even when the protocol itself is adjusted for. The protocol's cost to the reconstruction code (stage
    125's nuisance) is too small to see here. A stronger instrument or all 826 subjects might show it, but that would
    be a new stage with its own rules.

