# The audit's pilot (known before stage 249's rules)

Unchanged copies of the scratchpad files from the 17 Dec 2026 audit of a Codex review (desktop session 772b0187;
scratchpad 73590456), run 10:12–10:23 on simulated data only, before stage 249 existed.

- `reenc_check.py`: seeds carrying the same 20 latent directions (8 leading, all 12 anatomy-free) through
  three-layer additive coupling flows of strength gamma, no fingerprint, no unit noise; stage 240's
  `noise240.agreement_sw` and `core240.anatomy`, plus a self-join control (a seed's code next to two flows of itself).
  Run with stage 240's PYTHONPATH (see `causal/stage240/run_noise240.sh`).
- `agree.log`: the first sweep, with 14 carried directions; its negative values come from whitening a rank-14 code's
  six empty directions (the script was then changed to carry 20). The second sweep (20 directions, two draws per
  gamma) was printed to the terminal only: a_new 1.000, .994, .974, .945, .886, .737, .559 at gamma 0, .25, .5, .75,
  1, 1.5, 2 (means of two draws).
- `full_g175.json`, `full_g175.log`: four draws at gamma 1.75 in full mode.
