# Stage 88: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 2382–2463 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 88: do alignment and entropy tell a complete 8-unit code from an incomplete one? (no training; rules written 27 Nov about 12:25, before any of its results)

- **Why.** Section 5's account of the matched-width failure has three claims, none measured. (1) At the resolution a
  batch sees, a code that drops the weakest own-part direction and bends a curve through the freed unit is spread as
  evenly as a complete code: entropy cannot tell them apart. (2) The curve is better aligned across the views, because
  each view reads the weakest own part only partly: alignment prefers the curve. (3) So the objective does not prefer
  the complete code. If complete codes reach a lower loss instead, failures are worse optima of the same objective (an
  optimization failure, as item 70's slow repair suggests), and the theory section must say so.
- **Codes.** The fixed bank's 8-unit codes with hold verdicts, from the stored-gauge exports in `causal/pool/` (as
  every verdict): stage 75's nine cells × seeds 42, 2–5 (`pool_check.ARMS`, verdicts by `pool_check.verdicts`) and
  stage 76 B's ten A100 codes (seeds 6–15, `causal/stage76/new_seeds.json`).
  - **Pairs:** each holder with each failure of the same cell. The rules use the 59 pairs of the cells whose InfoNCE
    acts on the code itself (e500, e100, cont, red, pca, harm, ae500). The two projector cells' 10 pairs (proj64,
    aproj64: their loss acts on a head's output, and they have no logs on the PC) and tau1 (no holder) are described.
- **The loss's two parts** (`entropy_alignment.py`, the training's InfoNCE exactly: temperature .1, cosine, each
  view's code standardized per unit over the batch, the other view's codes as the negatives, both directions). On a
  batch the loss is the sum of:
  - the alignment part, −2 × the mean cosine between a subject's T1 and FLAIR codes ÷ .1;
  - the entropy part, the mean over rows and columns of log Σ exp(cosine ÷ .1). Lower means the subjects are more
    spread out.
  - Three resolutions on the 2,000 training subjects: code batches as training builds them (each subject with its 31
    nearest neighbours in the code, both views standardized and concatenated, `cb.nearest_neighbours`; 2,000
    batches); uniform batches of 32 (2,000, the same subjects for every code); the whole set (one batch of 2,000).
- **The objective as trained:** the logged InfoNCE (`global`) and prediction term over each run's last 2,000 steps
  (the mean of its last 40 logged 50-step averages, `logs/RUN.log`).
- **Rules** (P = the share of the 59 pairs in which the failure's value is lower; training subjects):
  - A, alignment (the whole set's alignment part): the theory is supported if P ≥ .75 (failures better aligned),
    contradicted if P ≤ .25; otherwise mixed.
  - E1, entropy at the training's resolution (the entropy part in code batches): cannot tell them apart (supported)
    if .30 ≤ P ≤ .70; tells them apart (contradicted) if P ≤ .20 or P ≥ .80; otherwise unresolved.
  - E2, entropy over the whole set: holders more spread (supported) if P ≤ .25; contradicted if P ≥ .50; otherwise
    unresolved.
  - O, the objective as trained (logged InfoNCE): does not prefer complete codes (supported) if P ≥ .40; prefers them
    (contradicted: failures are worse optima) if P ≤ .20; otherwise unresolved.
- **Described:** the same on the 1,000 test subjects; the entropy part in uniform batches; the code-batch alignment
  part and loss; each code's smallest canonical correlation between its views (fitted on training subjects, read on
  test subjects: the worst-aligned direction); TwoNN of each view's code on the sphere; the logged prediction term
  and the sum; the paired differences' sizes against the spread between seeds; the projector cells and tau1; and
  stage 82b's 8-unit charts of the five 10-unit parents beside the parents (not trained on InfoNCE, so they show only
  what the loss would say about a complete code).
- **Check first:** the script's loss equals the trainer's `infonce_loss` on random codes, and its two parts sum to it
  (a unit test).
- **Expectation, written before any result:** A supported; E1 cannot tell them apart; E2 supported; O unresolved,
  leaning to holders (P .20–.40), because 40,000 more steps slowly repaired seed 42 (item 70), so the loss's slope
  points to completeness, weakly. Failures' smallest canonical correlation higher than holders'. The charts align as
  well as their parents and spread less.
- **Files:** `causal/stage88/` (`entropy_alignment.txt`, `.json`); `tests/test_entropy_alignment.py` (7 tests; the
  parts sum to the trainer's `infonce_loss` to 6 decimals).
- **Read 27 Nov about 12:45** (59 pairs, training subjects; P = the share of pairs in which the failure's value is lower):

  | rule | P | failure − holder, median | seed SD | verdict | expectation |
  |---|---|---|---|---|---|
  | A, alignment over the whole set | .49 | +.008 | .121 | mixed | supported: wrong |
  | E1, entropy in code batches | .54 | −.007 | .160 | supported: cannot tell them apart | right |
  | E2, entropy over the whole set | .44 | +.080 | .673 | unresolved | supported: wrong |
  | O, logged training InfoNCE | .20 (12 of 59) | +.016 | .027 | unresolved, one pair from contradicted | right |

  - **Alignment is at its floor in every code.** The T1–FLAIR cosine is .955–.992 (the part's floor is −20, the codes
    read −19.1 to −19.8), and each code's worst-aligned canonical direction reads r .895 in holders and .894 in
    failures (medians). Alignment pays nothing for the weak own part here, so the draft's "alignment prefers the
    curve" is not seen. Measured on clean images; training aligned independently jittered views.
  - **The loss's entropy estimate cannot see the lost direction at any resolution 2,000 subjects allow:** P .54 in
    code batches, .44 in uniform batches, .44 over all 2,000. It does see a gross loss of spread: tau1's codes (3–4
    own directions) read 20.3–20.9 in code batches against 18.2–19.3. TwoNN leans the theory's way (failures lower in
    71% of pairs, median −.30 against a seed SD of .37).
  - **The objective as trained prefers complete codes, weakly.** Holders' training InfoNCE is lower in 47 of 59 pairs
    and in 6 of 7 cells' means, by a median .016 (about 6% of the loss; seed SD .027). Post hoc, not in the rules:
    within cells the training loss falls as the code's last value rises (rank correlation −.55 over 40 codes). Not
    reliably: a failure has its cell's lowest training loss in two cells (ae500 s8, last .01, the lowest of all ten
    A100 runs; pca s3).
  - Described: recomputed on the exports, the code-batch loss is lower for holders in 64% of pairs (training
    subjects) and 75% (test). The projector cells match the rule cells (test code-batch loss higher for failures in 10
    of 10 pairs). The 8-unit charts align slightly less well than their parents (−19.3 to −19.5 against −19.5 to
    −19.8), spread more over the whole set (25.8–26.2 against 27.2–28.8) and have a higher code-batch loss (.62–.78
    against .44–.69).
  - **Reading.** Section 5's claim (1) holds, and more broadly than written: InfoNCE's entropy estimate is blind to one
    lost direction at every resolution 2,000 subjects allow. Claim (2) is not supported: every code is aligned near
    the floor, so alignment does not trade the weak direction away. Claim (3) needs softening: the objective prefers
    the complete code, but by less than the spread between seeds and not in every run. A failure looks like a
    slightly worse optimum that training leaves slowly or not at all (items 52, 70; stage 86), which also fits the
    seed and GPU lottery (finding 1). Changing the theory text is the user's call.

