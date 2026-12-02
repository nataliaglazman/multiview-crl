#!/bin/bash
# Stage 107 on the PC (rules in HANDOFF section 6, written 2 Dec about 09:15 before any result; E1's early stopping
# recorded about 09:50, before any bank result): every estimator on the main bank's 33 codes (|C| = 7) and the drawn
# bank's 19 code-batch codes (|C| = 10), at ADNI's sizes and at full size; P0 on the main bank's 16-32-unit codes.
# Writes causal/stage107/bank.json (resumable) and summary.txt.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage107
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_
Q=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_abl_codebatch_predict1_
pairs=()
add() {  # LABEL RUN: the run's pool export
    [ -f "$D/causal/pool/$2.npz" ] || { echo "missing pool export $2"; exit 1; }
    pairs+=("$1=$D/causal/pool/$2.npz")
}
for s in 2 3 5; do add "m8_s$s" "${P}c8_20k_s$s"; done
for s in 6 10 11 12 13; do add "m8_s$s" "${P}c8_20k_a100_s$s"; done
for s in 66 67 68 69 70 71 72 73 74 75; do add "w10_s$s" "${P}c10_20k_a100_s$s"; done
for w in 16 24 32; do for s in 76 77 78 79 80; do add "w${w}_s$s" "${P}c${w}_20k_a100_s$s"; done; done
for w in 12 14 16; do add "d${w}_s42" "${Q}c${w}_20k"; for s in 3 4; do add "d${w}_s$s" "${Q}c${w}_20k_s$s"; done; done
for s in 46 47 48 49 50 51 52 53 54 55; do add "d13_s$s" "${Q}c13_20k_a100_s$s"; done
echo "$(date +%H:%M) stage 107 bank: ${#pairs[@]} codes"
nice -n 10 "$PY" "$S/width_estimators.py" bank "$S/bank.json" "${pairs[@]}" --device cuda --full
nice -n 10 "$PY" "$S/width_estimators.py" read "$S/bank.json" > "$S/summary.txt"
echo "$(date +%H:%M) stage 107 bank done"
