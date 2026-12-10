# Stage 100: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 3794–3880 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 100: does AnInfoNCE complete the matched-width code? (rules written 1 Dec about 11:40, before its runs; the user asked for it)

- **Why.** Rusak et al. (AISTATS 2025) show that plain InfoNCE loses latents that change more between the two views
  than others, and that AnInfoNCE recovers them with a learned weight per code dimension.
  - Our matched-width failures lose the weakest content direction, the ventricle–burden own part, which each view
    reads only partly. In their terms that is a latent of lower concentration.
  - The paper says no change to training fixes the matched width. This tests the most relevant published change.
  - If AnInfoNCE completes our 8-unit codes, training wide and charting becomes one of two remedies. If it does not,
    our gap is not the one it closes.
- **The arm.** The frozen recipe at 8 units on the fixed-position bank, with the cosine InfoNCE replaced by
  AnInfoNCE (`warm_an.py --anisotropic`).
  - The similarity is −Σᵢ λᵢ (uᵢ − vᵢ)² on each view's batch-standardized code put on the unit sphere, with one
    learnable λᵢ > 0 per unit, shared by the two views, and no temperature.
  - λ starts at 1 / (2τ) = 5, where the loss is the recipe's exactly. A check on random codes agreed to 2e-7 at
    batches of 8 and 32.
  - λ learns at 1e-3 (AdamW on log λ, no weight decay, as `--critic-lr`'s group).
  - Everything else is unchanged: residual input, jitter 2, rotate 3, code batches (500, 31), prediction weight 1,
    batch 32, 20,000 steps.
  - A 40-step smoke run on the PC trained, logged λ, saved, and built a bundle through `causal_bundle.py`.
- **Runs.** Seeds 6–15 (stage 76 B's), as two A100 jobs of five: `burden-s100-a` (6–10) and `burden-s100-b`
  (11–15). Names `…fixedpos_abl_codebatch_predict1_aninfonce_c8_20k_a100_sN`; labels `an8_sN`.
- **Reference.** Stage 76 B's ten cosine-InfoNCE codes at 8 units, same seeds: 5 of 10 hold (item 61).
  - s6, s10, s11, s12 and s13 hold; s7, s8, s9, s14 and s15 fail.
  - Both arms are read by one `pool_check.py detect` call, so the same rule reads both.
- **Verdict per code:** `pool_check.py detect`'s linear hold rule, as every verdict.
- **Rule G, on the ten AnInfoNCE codes:**
  - 8 or more hold: **works.** AnInfoNCE completes the matched-width code. The paper then presents training wide and
    charting as one of two remedies, and drops "no change to training fixes it".
  - 5 or fewer hold: **fails.** No better than the reference's 5 of 10, so our matched-width gap is not the one
    AnInfoNCE closes.
  - 6 or 7 hold: **unresolved.**
- **Described only:**
  - seed by seed against the reference: which of its five failures AnInfoNCE holds, and the reverse;
  - the learned λ at the end (its spread across units);
  - each factor's own-part R² (`detect`'s `last` and `worst`), and stage 96's non-linear readout;
  - the cross-seed score (`panel_check.py`), and the recipe's cosine loss, logged as "cosine".
- **Expectation, written before it runs: fails or unresolved, 4–7 of 10 hold.** Confidence is moderate.
  - For: our failures split by seed, while AnInfoNCE's paper shows InfoNCE losing a latent in every seed. Per-unit
    critic weights inside the cosine did not move burden's own part (stages 29 and 31, field-off bank), and nine
    other changes at 8 units failed.
  - Against: a learned λ lowers exactly the cost our account blames, since keeping a direction the views read only
    partly costs agreement.
- **Caveats, fixed now.**
  - AnInfoNCE's assumptions hold only loosely here. The views are two modalities, the content is causally coupled
    and not uniform, and a view reads a factor partly through rendering rather than through latent noise.
  - Its appendix says batches must grow with dimension and concentration. This arm keeps the recipe's batch of 32,
    as the reference had. A failure here is a failure at that batch; a larger batch would be a separate test.
- **Scoring (PC, about an hour):** after stage 99's scoring, which the other session signals.
  - Fetch the runs, then bundles and one `detect` with both arms.
  - Then stage 96's readout and `panel_check.py`, both described only.
- **Files.**
  - `warm_an.py` is the cluster's tracked `warm.py` (1bf7c96, sha256 `69506dc9…`) plus `--anisotropic`; its diff
    is in `causal/stage100/warm_an.diff`. On both machines it sits beside the tracked `warm.py`, which stays
    untouched.
  - `causal/stage100/job.sh`, `submit.sh`, `wait.sh`, `score.sh` and `summary.py` (tested on stand-in data).
- **Submitted 1 Dec 11:09–11:10** by the user, who ran `submit.sh`. Auto mode had refused it to this session.
  - Both jobs were running at 11:20.
  - The cluster's copies match the PC's: `warm_an.py` sha256 `a1e18a32…`, `stage100/job.sh` `3dd7f23e…`.
  - At step 1,100 the AnInfoNCE loss was 6.27 against the recipe's cosine loss of 7.54 on the same code, so λ was
    already moving. Steps take 0.5 s, so training should end about 14:15.
  - The watcher, `wait.sh` (log `wait.log`), copies the runs back. Scoring (`score.sh`) waits for the other
    session's signal that stage 99's scoring is done.
- **Scoring moved earlier** (the user asked for the result sooner). The other session agreed, since its training
  runs until about 15:30–17:00. `score_early.sh` scores finished seeds as `score.sh` will.
- **Early read, 1 Dec 14:26** (`causal/stage100/early/detect_s7_9_10_12_13_15.txt`; seeds 7, 9, 10, 12, 13 and 15,
  each beside the same seed's reference in one detect call). **Rule G fails, whatever the last four seeds do.**
  - AnInfoNCE holds 0 of 6. The reference holds 3 of the same 6 (s10, s12, s13).
  - With four seeds to come, AnInfoNCE can reach at most 4 of 10, and the rule fails at 5 or fewer.
  - Described: AnInfoNCE's failures are partial. Last values are .01–.41; s13 has .41/.39, missing by .01 in FLAIR.
    The reference's failures sit near 0 (s7 .00, s9 −.02). At s6's end the learned λ spans 9.7 to 43.
  - **Expectation** (fails or unresolved, 4–7 of 10): fails, and lower than expected.
  - **Reading:** a learned per-unit metric does not complete the matched-width code. At these seeds it holds less
    often than the cosine InfoNCE. The paper's gap is not the one AnInfoNCE closes. `score.sh` reads all ten (one
    detect call) once they are back, for the record.
- **Read in full, 1 Dec 15:20** (`causal/stage100/summary.txt`; all ten seeds and their references in one detect
  call). **Rule G fails: AnInfoNCE holds 1 of 10 (s6). The cosine reference holds 5 of 10**, matching item 61 under
  today's detect.
  - The arms differ at s10, s11, s12 and s13, where the reference holds and AnInfoNCE fails. No seed goes the other
    way.
  - Described: read non-linearly (stage 96's kernel readout, last value), AnInfoNCE's codes reach at least .40 in
    both views in 7 of 10, against the reference's 6 of 10.
    - Its failures sit between .39 and .57 non-linearly, but .01–.41 linearly.
    - So AnInfoNCE mostly keeps the content in a form the linear rule cannot read. Its theorem promises a linear
      (block-orthogonal) relation to the latents, which does not hold here, where its assumptions do not.
  - Learned λ at the end spans about 7–14 (smallest unit) to 33–43 (largest) in every seed.
  - **Expectation** (fails or unresolved, 4–7 of 10): the verdict right, the count too high.

