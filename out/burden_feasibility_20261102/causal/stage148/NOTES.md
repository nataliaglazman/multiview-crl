# Stage 148: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 9369–9505 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 148: is stage 147's association information the autoencoders lack, and is it specific to the contrastive objective? (a strong base, the roles swapped, acquisition, and a leak check; two new 64³ autoencoder seeds; rules written 7 Dec about 13:35, before its code ran and before any result; multiview-crl-62 proposed the swap and the partner fix; the user said "ok" to these rules with the clean fix)

- **Why.** Stage 147 found the contrastive content associated with 19 of 29 labels (partial R² .01–.06), but given
  only the autoencoders' top 10 linear components. Stage 146's flexible base found nothing. Three things could make
  stage 147's associations something other than contrastive information the autoencoders lack:
  - a weak base;
  - a leak: kernel shrinkage leaves autoencoder-predictable signal in the residual, and the partner seeds rebuild it;
  - leftover variance that any code's residual carries.
- **Part A, two more 64³ autoencoder seeds** (one A100 job).
  - Stage 120's `train.py` (aca825732bfd), unchanged, on `bank_n4_64`, with seeds 1 and 2 (stage 120's is 42).
  - **Precondition C:** each view of each seed stops on patience before the cap; otherwise the swapped arm is not
    read.
- **Part B, the arms** (CPU, after A). Each arm's content uses stage 143's construction and stage 141's five folds,
  over all subjects, with L its top five directions (both views side by side).
  - **C147**, stage 147's arm, unchanged: Y the contrastive seed 42; E the 64³ (seed 42) and 16³ autoencoders; the
    partners contrastive seeds 1 and 2.
  - **C1**, contrastive with one autoencoder: Y the contrastive seed 42; E the 64³ autoencoder seed 42; the partners
    contrastive seeds 1 and 2.
  - **A1**, the roles swapped: Y the 64³ autoencoder seed 42; E the contrastive seed 42 cut to its top 14 components
    (the autoencoder's width); the partners 64³ autoencoder seeds 1 and 2.
  - **Cx**, mismatched partners (described): C1 with stage 131's 2 mm contrastive seeds 1 and 2 as the partners.
- **The bases,** each with an intercept. The "other codes" are E's codes: both views, side by side.
  - **B10:** the other codes' top 10 principal components (stage 147's base).
  - **Strong:** B10 plus the target's cross-fitted kernel prediction from the other codes in full (stage 105's
    readout, five folds over the target's subjects).
  - **Acquisition:** either base plus the one-hot site, T1 and FLAIR protocol families, ADNI4 protocol, phase and
    field strength (stage 125's pinned `adni_audit.py`).
- **Targets and tests:** stage 147's 26 linear targets and three prognosis tests, with its partial R², 2,000
  Freedman–Lane permutations and Cox and weighted-slope models (its pinned `leftover_tests.py`). Benjamini–Hochberg
  runs at q = .05 within each arm and base.
  - For prognosis, the strong base adds the cross-fitted kernel prediction of the outcome (the event indicator, or
    the slope) from the other codes.
- **Rule S: does stage 147's association survive a strong base?**
  - Read on C147 with the strong base and acquisition.
  - **Survives** if at least 10 of stage 147's 19 associated tests stay associated, and their median partial R² is
    at least half of stage 147's.
  - **Vanishes** if 2 or fewer stay associated.
  - Otherwise partly.
- **Rule W: is it specific to the contrastive objective?** C1 against A1, both with the strong base and acquisition.
  n is the number of the 29 tests associated, and m the **mean** partial R² over the 26 linear targets.
  - **Specific** if n_C1 ≥ max(5, 2 n_A1) and m_C1 ≥ 2 m_A1.
  - **Not specific** if n_A1 ≥ .75 n_C1 **and** m_A1 ≥ .75 m_C1, with n_C1 ≥ 1.
  - Otherwise partly. If neither arm has an association, W is "neither".
  - **Amended 7 Dec about 13:38, before any code ran on data.** The stand-in tests showed the flaw. W first used
    the median and an "or". Whenever fewer than half the targets are associated, both medians sit at the noise
    floor (about K/n), so any pair would have been called not specific, even 10 associations against none. The
    mean carries sparse associations, and the floor is the same in both arms (same K and subjects).
- **Leak check (described):** how much of each arm's L the other codes predict (cross-fitted kernel, pooled R² over
  the five directions). Read as clean under .03 and leaking over .10.
- **Replicas** (otherwise part B is not read):
  - C147 with B10 reproduces stage 147's partial R² for all 26 linear targets within .005, and its three prognosis
    statistics (partial R² within .005, Cox LR within .05);
  - C147's content shares match stage 143's within .005.
- **Described:** every arm × base × target cell (partial R², p, q), Cx, each arm's content share and L's share, and
  the new seeds' training.
- **Expectation** (written before any result; confidence low):
  - S partly: the cognitive associations shrink by about half under the strong base, and CSF and tau lose
    significance.
  - W partly: A1 carries associations too, partly through acquisition, but fewer once acquisition is in the base.
  - The leak check is between .03 and .10 for C147.
  - The new seeds stop on patience near epochs 30–40, as stage 120's did.
- **Run.** One Run:ai A100 job (`burden-s148`): part A, then part B, as stage 144. It is submitted only with the
  user's OK. It reads stage 146's tables on the cluster; only `score.json` and the training records come back.
- **Ready 7 Dec about 13:39. Submitted 7 Dec at 13:42 as `burden-s148`** (A100), after the user said "yes". Every
  check passed. Files in `causal/stage148/`:
  - `swap_tests.py` (e37c6a4771c6), with pinned copies of stages 139–147's modules.
  - `test_swap_tests.py` (48d2535657b1): 5 tests pass.
    - A strong base cuts a leak's partial R² by more than half and keeps a signal of L's own (at least 80%).
    - Arms sharing E share the cached prediction.
    - The leak check reads a function of the other codes and not noise.
    - Rules S and W on constructed cases, including the amendment's case (as many associations, but smaller:
      partly).
    - The replicas, and C failing.
  - **A limit, found by the tests before any data:** a strong base cannot erase a leak whose autoencoder signal
    is estimated rather than known; it shrinks it. Rule S's survival is therefore an upper bound on
    information the autoencoders lack. The swap, A1, shares the limit, which is what makes W a fair comparison.
  - `job_s148.sh` (dc67311ed390), `submit_s148.sh` (82bc8824effc; A100; it checks stage 120's `train.py` is
    aca825732bfd), `wait_s148.sh` (d96fca5bdcc0).
- **Amendment, 7 Dec at 17:45: the conversion Cox test under acquisition bases.** The job's log shows divide-by-zero
  and invalid-value warnings from `cox_fit` (stage 147's pinned code, lines 154–157) during C147's B10+acq cell.
  - **Likely cause:** with the site and protocol dummies in the Cox base, a level with no conversions sends a
    coefficient to infinity, the risk-set sum underflows to 0, and the log partial likelihood becomes NaN. Nothing
    catches it, and `null >= obs` is False for a NaN, so the permutation p-value is biased small. If the
    observed fit is NaN, p is at its minimum.
  - **What this changes:** `conversion_cox` in the B10+acq and strong+acq cells of every arm is unreliable. Rule S is
    read twice:
    - as written;
    - with conversion left out of those cells (counts out of 28; stage 147's 19 becomes 18 associations, since
      conversion was among them).
    Both readings are reported. If they differ, S is reported as "not settled by conversion" with both values. The
    B10 and strong cells (no acquisition) are unaffected, and so is stage 147.
  - **Timing:** this amendment was written after C147's strong+acq count was in the log (12 of 29), but before it
    was known which labels those are. C1's and A1's ruled cells had not run.
  - **Not a fix.** A rerun would stratify the Cox model by site rather than enter site as dummies, and treat a
    non-finite fit as a failed permutation. It needs the user's OK.
  - **The pace.** Part B is slower than the "about an hour" estimate: five cells took 13:46–16:58. The site dummies
    make each Cox fit about 15× slower (0.28 s against 0.02 s on stand-in data). If one cell writes nothing for 120
    minutes, `wait_s148.sh` stops early; it is then restarted, and the job is not touched.

- **Read 8 Dec, 00:18 (job DONE) to about 00:25. Replicas hold** (stage 143's shares; stage 147's statistics 29 of 29);
  **precondition C holds** (seeds 1 and 2 stop on patience, best epochs 38–43, runs of 88–93). 1,552 subjects, all
  with acquisition. `rules.txt`, `rules.json` and `score.json` are in `causal/stage148/`.
  - **S: survives.** 12 of stage 147's 19 stay associated under the strong base and acquisition, and their median
    partial R² is .018 against .032 (ratio .56, the threshold .50). The 17:45 amendment's reading, with conversion
    left out of the acquisition cells: 11 of 18, the median unchanged, so **survives both ways**.
    - What stays: MMSE, diagnosis, ADAS13, CDR-SB, FAQ, MoCA, RAVLT immediate and delayed, logical memory
      delayed, animal fluency, GDS, conversion (Cox LR 18.7, q .039).
    - What goes: age (q .051), CSF tau (.055), p-tau and Aβ42/40, entorhinal tau PET, CDR-SB decline. **The
      fluid and PET markers do not survive in C147.**
  - **But the leak check reads leaking in every contrastive arm:** the other codes predict .422 of C147's L, .204 of
    C1's and .187 of Cx's (leaking is over .10). A1's is .048. The tests showed that a strong base shrinks a leak
    but cannot erase it, so S's survival is an upper bound on information the autoencoders lack, and with a leak of
    .42 it is a loose one.
  - **W: partly.** C1 has 16 associated (mean linear partial R² .027), A1 13 (.018). The swapped arm carries most of
    the same labels: cognition, diagnosis, GDS, trails B. C1 is larger on most targets (MMSE .041 against .024,
    diagnosis .035 against .016), and only C1 reaches age (.029 against .007), NfL and meta-temporal tau PET
    (q .050 and .047). A1 alone reaches ancestry (not white .098, the largest cell in the table) and handedness.
    The leak asymmetry (C1 .20 against A1 .05) favours C1, so W's "partly" is itself an upper bound for the
    contrastive side.
  - **Described.**
    - Acquisition raises A1's count from 7 to 13: scanner variance in the autoencoder's content masks its label
      signal until it is in the base.
    - Cx (2 mm partners) has the most associations (19 under the strong base and acquisition), adding NfL, GFAP,
      meta-temporal tau and both decline slopes; leak .187.
    - Content shares: C147 .062 / .057, C1 .164 / .159, A1 .463 / .414 (T1 / FLAIR). The autoencoder holds far
      more that the contrastive code does not predict than the reverse.
    - The Cox warnings (17:45 amendment) did not produce a NaN statistic: every Cox LR is finite. Whether permuted
      fits failed is not recorded.
  - **Against the expectation.** S: partly expected, survives (by .06 on the median ratio). The markers lost
    significance as expected. W: partly, as expected, but acquisition raised A1's associations rather than lowering
    them. The leak, .03–.10 expected, is .42 for C147: **wrong**. The seeds' best epochs 38–43, as expected.
  - **Reading.** Each objective's content relative to the other carries a small amount (1–4% of variance) of the
    same general disease-severity signal: cognition, function, diagnosis. The contrastive side is somewhat larger and
    leans toward age and AD markers, but it leaks more, and the markers do not survive in the main arm. This does
    **not** establish clinically relevant information specific to the contrastive objective. It does establish that
    neither code is a superset of the other in clinical content.

