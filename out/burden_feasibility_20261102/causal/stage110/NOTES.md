# Stage 110: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 4980–5042 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 110: does plain InfoNCE, the theorem's own objective, hold at the matched width? (rules written 2 Dec about 12:35, before its runs, scripts or results; the user asked for it)

- **Why.** The paper says that even a strong recipe misses identifiable content at the matched width. That needs a
  baseline: the theorem's training objective as stated, InfoNCE with independent uniform negatives and nothing else,
  at the same width, seeds and GPU type. The outline lists it as the only new training before 22 Jan (to be read by
  13 Dec). Earlier evidence points the same way but is not this comparison:
  - stage 62 (one seed, 10 units) kept 4 of 7 own directions with uniform batches and no prediction term;
  - stage 85's arm without code batches (uniform batches with the prediction term) held 0 of 5 at 10 units.
- **The arm.** The cluster's tracked `warm.py` (1bf7c96, sha256 `69506dc9…`, the one that trained stage 100) at 8
  units on the fixed-position bank, with stage 76 B's flags minus the recipe's two training additions:
  - `--uniform` (32 distinct subjects drawn uniformly per batch) in place of `--code-batches 500
    --code-neighbours 31`. Without either flag `warm.py` matches batches on the true anatomy labels, so `--uniform`
    is needed.
  - No `--predict-weight` (default 0): no cross-view prediction term.
  - Unchanged: the residual input, TailCode pooling, `--t1key t1_04`, jitter 2, rotate 3, `--patch-weight 0`,
    InfoNCE (τ = .1, cosine on batch-standardized codes, cross-view negatives), batch 32, 20,000 steps, an eval every
    2,000.
  - So it differs from the reference only in how negatives are drawn and in the prediction term. It does not test
    a different encoder or input (GAP pooling, raw scans); stage 62's single-seed ablations cover those.
- **Runs.** Seeds 6–15 as two A100 jobs of five, through `runai_warm.sh` with 3 CPU threads: `burden-s110-a` (6–10)
  and `burden-s110-b` (11–15). Names `ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_plain_c8_20k_a100_sN`;
  labels `plain8_sN`. Training about 2.5–3 hours.
- **Reference.** Stage 76 B's ten codes at 8 units, same seeds, A100s: 5 of 10 hold (s6, s10, s11, s12, s13; item 61,
  matched under today's detect in stage 100). Both arms are read by one `pool_check.py detect` call.
- **Verdict per code:** `detect`'s linear hold rule, as every verdict.
- **Rule P, on the ten plain codes:**
  - **2 or fewer hold: the recipe is stronger.** The paper reports plain InfoNCE's count beside the recipe's 5 of 10
    as the matched-width baseline: the theorem's own objective misses more often; the recipe's additions raise the
    rate to about half, and no further change raises it more (finding 3).
  - **5 or more hold: the additions do not help at matched width.** The paper drops "strong recipe" from the claim
    and reports the failure rate as the objective's own.
  - **3 or 4 hold: unresolved.**
  - At ten seeds, 2 against 5 is not a significant difference by itself (one-sided Fisher p ≈ .17; 0 against 5 is
    p ≈ .016). The rule is a reading fixed in advance, not a test; the paired seeds are described.
- **Described only:**
  - seed by seed against the reference: which of its five holders plain InfoNCE also holds, and the reverse;
  - each code's last and worst own-part R² per view (`detect`'s `last` and `worst`);
  - stage 96's non-linear readout (kernel last value) for both arms, since the headline may define "complete"
    non-linearly;
  - the InfoNCE loss and the cross-view code correlation at the last eval, against the reference (the losses are
    not comparable across batch rules: code batches hold harder negatives).
- **Incomplete runs.** The rule reads all ten seeds; a seed that does not finish is rerun once before reading.
- **Expectation** (written before it runs; confidence high): **the recipe is stronger, 0–2 of 10 hold.** Stage 85's
  arm without code batches held none at 10 units, and code batches beat uniform batches on every factor (items 41,
  42 and 44). In check S4, a faint factor was never learned with ordinary batches at either width: strong factors
  tell a uniform batch apart, so the weak own parts earn nothing. Against: the reference's failures are a seed
  lottery at 8 units, and the arm keeps every input and pooling choice that helps.
- **Scoring (PC, about an hour).** `wait.sh` copies the runs back. `score.sh` waits while another scoring runs on the
  PC, then builds bundles, makes one `detect` call with both arms, runs stage 96's readout, then `summary.py` (rule
  P). The cross-seed panel score is not computed.
- **Files** (`causal/stage110/`): `job.sh`, `submit.sh`, `wait.sh`, `score.sh`, `summary.py`, `test_summary.py`.
- **Amended before submission, about 12:36** (no run existed): the described "validation top-1" became the
  cross-view code correlation, since `report.json` holds no top-1, and the line on incomplete runs was added.
- **Submitted 2 Dec 12:37** with the user's OK ("Yes, submit"). Before it, `test_summary.py` passed (3 tests) and
  every read-only check in `submit.sh` passed. The cluster's tracked `warm.py` is 69506dc92387, and the copy of
  `stage110/job.sh` is cfaebfe55daa. Stage 85's arm without code batches ran these exact flags plus `--predict-weight
  1` and finished. `wait.sh` (PC, in the background) copies the runs back and starts `score.sh` when all ten are
  done.
  - All ten were training at 13:04. Job a (6–10) started at 12:48 and job b (11–15) at about 13:03. The logged
    command is the rule's: `--pool tail --t1key t1_04 --uniform --residual --jitter 2 --rotate 3 --patch-weight 0
    --content-units 8 --contrastive-loss-type infonce`, with no code batches or prediction term. Steps take about
    0.33 s, so training should end about 15:00–15:15 and the read come about 16:00–16:30.
- **Scored 2 Dec 15:30–15:39** (`causal/stage110/summary.txt`, `detect.txt`, `a.txt`). All ten runs had finished by
  15:29, so none needed a rerun. `wait.sh` copied them back, and `score.sh` built the ten bundles, made one `detect`
  call with both arms and ran stage 96's readout. The paper-outline session was idle from 2 Dec about 15:40 to 10 Dec,
  so this read was written on 10 Dec. Stages 111 and 116 had already cited the summary.
- **Read 10 Dec about 12:35 (item 88; `causal/stage110/summary.txt`): rule P, the recipe is stronger.**
  - **Plain InfoNCE holds in 0 of 10.** The reference (stage 76 B's recipe, the same seeds, in the same `detect`
    call) holds in 5 of 10: s6, s10, s11, s12 and s13, as item 61.
  - Seed by seed: the arms differ only at the recipe's five holders. No seed holds under plain InfoNCE and fails
    under the recipe.
  - Plain InfoNCE's last own-part value is −.01 to +.04 in every code and view. Its ventricle–burden worst direction
    is .01–.29. The recipe's holders read .46–.63 for the last value.
  - **Read non-linearly, as the user's completeness criterion asks** (stage 96's kernel hold: both kernel-ridge
    values at least .40 in both views, `a.json`'s `holds_kernel`). The summary's line tests only the last value, and
    gives the same counts:
    - plain InfoNCE is complete in 0 of 10 (kernel last value .01–.24, worst direction .05–.42);
    - the recipe in 6 of 10, its five holders plus s15 (kernel .59 / .56).
  - At the last eval, plain InfoNCE's loss is .206–.240 and its cross-view code correlation .857–.946. The recipe's
    are .239–.325 and .968–.992.
    - The losses are not comparable: code batches hold harder negatives.
    - Every plain code's correlation is below every recipe code's.
  - The rules noted that 0 against 5 of 10 gives a one-sided Fisher p of about .016. The rule is a reading fixed in
    advance, not a test.
  - **Expectation** (the recipe is stronger, 0–2 of 10; confidence high): **right.**
  - **Reading.**
    - The theorem's own objective, InfoNCE with independent uniform negatives and nothing else, misses content at the
      matched width in all ten seeds, read linearly or non-linearly.
    - The recipe's two additions (code batches and the prediction term) raise this to about half: 5 of 10 linearly,
      6 of 10 non-linearly.
    - For the paper: plain InfoNCE's 0 of 10 is the matched-width baseline beside the recipe's 5 of 10. The "strong
      recipe still fails" claim stands.
    - This stage does not separate the two additions. In stage 85, uniform batches with the prediction term held
      0 of 5 at 10 units, which points to code batches.
