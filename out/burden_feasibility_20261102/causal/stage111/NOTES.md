# Stage 111: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 5043–5141 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 111: does check S10's Euclidean loss hold at the matched width on the bank? (rules written 2 Dec about 15:25, before its code, runs or results; the user asked for it)

- **Why.** The paper says no change to training fixes the matched-width code (8 units for 7 factors). The recipe
  holds every own part linearly in 5 of 10 seeds (stage 76 B). Check S10's loss has never been tried on the bank.
  - Each view's code is standardized over the batch, as the recipe's is, but not put on the sphere.
  - A pair's logit is minus its squared distance averaged over the code's units, over τ = .2.
  - For rows all of length √8 (8 standardized units), these logits are exactly the recipe's (cosine − 1)/.1. So the
    one change is that a row's length now counts.
  - A possible mechanism: at 8 units, the cosine sees only a 7-dimensional sphere, and 7 factors must be bent around
    it. That would cost linear readability but not content, which is what fails at |C| (stages 96–97: kernel 28 of
    28, linear 14 of 28). If so, this loss should hold more often.
  - Check S11's control arms test the same loss in simulation tonight. Neither result waits for the other.
- **Code:** `causal/stage111/warm_euc.py`. It is the cluster's tracked warm.py (commit 1bf7c96, sha256 69506dc9…, the
  version stages 76 B, 100 and 110 ran) plus one option, `--euclidean TAU`.
  - In place of the main InfoNCE it uses `euclidean_infonce`: logits −mean over units of (a − b)², over TAU, on the
    batch-standardized code. Cross-view negatives only, both directions summed, as the recipe's.
  - The recipe's cosine loss on the same code is logged as "cosine" and not trained.
  - It refuses `--tau`, `--queue`, `--hard-negatives`, `--critic-weights`, `--entropy-units`, `--projector`,
    `--half-views`, `--remainder-units`, `--supervise`, a patch loss and GAP pooling.
  - The diff against warm.py is `causal/stage111/warm_euc.diff`; the tests are `test_warm_euc.py`.
- **Arms.** Seeds 6–15; 20,000 steps, eval every 2,000; five seeds per Run:ai A100 job, THREADS=3, through
  `runai_warm.sh` with `WARM=warm_euc.py`.
  - Amended about 15:27, before any run: the copy sits beside the tracked warm.py in the cluster checkout's
    feasibility folder, as stage 100's warm_an.py did, because warm.py reads `reference/flags.txt` from its own
    folder. The rules first said `WARM=stage111/warm_euc.py`.
  - **E, the recipe with the loss (primary):** stage 76 B's 8-unit flags (stage 100's minus `--anisotropic`) plus
    `--euclidean 0.2`. Reference: stage 76 B at the same seeds, 5 of 10 hold (s6, s10, s11, s12, s13).
  - **EP, plain with the loss:** stage 110's flags (`--uniform`, no prediction term) plus `--euclidean 0.2`.
    Reference: stage 110 at the same seeds.
  - Jobs `burden-s111-e-a` (6–10), `-e-b` (11–15), `-p-a` and `-p-b`. Runs
    `…fixedpos_abl_codebatch_predict1_euc_c8_20k_a100_sN` and `…fixedpos_abl_plain_euc_c8_20k_a100_sN`, new on both
    machines.
- **Verdict per code:** `detect`'s linear hold rule, as every verdict. One `detect` call holds all four arms: E,
  stage 76 B's recipe, EP, and stage 110's plain codes.
- **Rule L,** for each arm on its ten codes, the same thresholds:
  - **8 or more hold: the loss repairs the matched-width code.** For E, the paper's claim changes from "no change to
    training fixes it" to "the sphere costs it, and this loss fixes it", and the loss enters the method.
  - **5 or fewer hold: the loss does not help.** The claim stands, with one more change that does not fix it.
  - **6 or 7: unresolved.**
  - Against the reference's 5 of 10, 8 is not significant by itself (one-sided Fisher p ≈ .18; 9: .07; 10: .016).
    The rule is a reading fixed in advance, not a test; the paired seeds are described.
  - The paper's reading rests on E. EP says whether the loss also needs code batches and the prediction term.
- **Incomplete runs:** a seed that does not finish is rerun once before reading. The rule reads all ten.
- **Described only:**
  - seed by seed against each reference: which of its holders the new arm also holds, and the reverse;
  - stage 96's non-linear readout on the new codes;
  - each run's last-eval losses, the trained Euclidean one and the logged cosine, and its cross-view code correlation.
- **Scoring (PC):** `wait.sh` copies the runs back. `score.sh` starts only after stage 110's scoring has finished,
  and waits on the usual list of scoring processes. It builds bundles, makes one `detect` call with all four arms,
  runs stage 96's readout on the new codes, then `summary.py` (rule L).
- **Expectation** (confidence low):
  - E: unresolved, 6–8 of 10, leaning towards repair. For: S10's units hold linearly with this loss (6 of 6), and
    the sphere mechanism above fits stages 96–97. Against: S11 has not yet separated the loss from the views, and the
    mechanism is untested.
  - EP: 2–5 of 10. Plain batches have never held well on the bank (stage 85's arm without code batches held 0 of 5
    at 10 units).
- **Files** (`causal/stage111/`): `warm_euc.py` (9e105d57b0a4), `warm_euc.diff`, `job.sh` (ee39cedfa1ad),
  `submit.sh`, `wait.sh`, `score.sh`, `summary.py`, `test_warm_euc.py` and `test_summary.py`.
- **Ready, 2 Dec about 15:32; not submitted.**
  - 11 tests pass. The loss matches a direct computation, and with every row rescaled to length √8 it equals the
    recipe's cosine loss at τ .1 exactly. A row's length changes it but not the cosine; each view's shift and scale
    do not change it; one unit still gets a gradient. The script refuses the excluded options and a non-positive TAU.
  - A 60-step smoke run of each arm on the PC's bank ran to DONE. It printed the Euclidean line, rebuilt the code
    batches (arm E), and logged `global` (the trained loss) beside `cosine`. At step 50, arm E logged 12.30 / 12.83
    against stage 76 B s6's 12.50, and arm EP 7.38 / 8.73.
  - `submit.sh` makes every read-only check first and stops on any failure. `DRY=1` makes the checks without copying
    or submitting.
- **Check S11's control 7, around these rules.** Its first run's file was written at 15:24, a minute before the rules,
  and the other five at 15:26–15:31; I first read the S11 log at 15:32. In simulation, S10's loss with ordinary views
  at 7 units is complete in 0 of 6 and holds in 0 of 6 (last −.01 to .01). So in simulation the loss alone does not
  rescue the matched-width code, and S10's success came from its views. The rules and expectation above stand as
  written. Whether to submit, and with which arms, is the user's call.
- **Submitted by the user, both arms as written** (all four jobs; the run was not from this session).
  - According to multiview-crl-e0, which saw them on Run:ai at 16:59:
    - arm E running since 15:37, at steps 7,150–13,250;
    - arm EP since 15:54 and 16:10, at steps 7,800–12,850.
  - This session has not checked the cluster itself. Its attempt to start `wait.sh`, at 17:00, was blocked by the
    permission classifier. The user runs it, or allows it.
  - The submission came before check S11's full read (15:42); E only had been the recommendation since then. The
    rules stand for both arms.
- **Read 2 Dec 20:03** (`causal/stage111/summary.txt`, `a.txt`). `wait.sh` ran from about 17:05 (started outside this
  session), copied all 20 runs at 19:19, and `score.sh` scored them. **Rule L: the loss does not help, in both arms.**
  - **E, the recipe with the loss: 3 of 10 hold** (s11, s12, s14), against stage 76 B's 5 of 10 at the same seeds.
    It gains s14 and loses s6, s10 and s13.
  - **EP, plain batches with the loss: 0 of 10,** as stage 110's plain InfoNCE at the same seeds (0 of 10, its
    `summary.txt`).
  - Described:
    - Read non-linearly (stage 96's kernel readout, last ≥ .40 in both views): E 7 of 10, against the recipe's 6 of
      10 (stage 110's summary); EP 0 of 10.
    - E's failures are mostly partial: last .24–.38 in five seeds (s6, s7, s8, s9, s13), near 0 in two (s10 −.00,
      s15 .07). The recipe's failures at these seeds are mostly outright: near 0 in s7, s8, s9 and s14, .30 in s15.
    - Last-eval losses: E trained .272–.326 with the logged cosine at .209–.251, cross-view code correlation
      .966–.993; EP .263–.287, cosine .208–.227, correlation .894–.937.
  - **Expectation** (E unresolved, 6–8, leaning towards repair; EP 2–5): **wrong for both.**
  - **Reading.** Taking the code off the sphere does not repair the matched-width code, with or without the recipe's
    additions. The sphere mechanism is not supported, and finding 3 stands with one more change that does not fix
    it. Under the 3 Dec criterion (completeness, read non-linearly) E is no more consistent than the recipe (7
    against 6 of 10). The loss does not enter the method.

