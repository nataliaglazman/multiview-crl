#!/bin/bash
# Stage 106 A0 on the PC (rules in HANDOFF section 6, written 1 Dec about 22:30 before any result): the agreement curve
# on main-bank codes, where |C| = 7. The 16-, 24- and 32-unit codes (stage 99, s76-80) are ruled; the eight 8-unit
# holders and stage 97's ten 10-unit codes are described. Writes causal/stage106/bank.json.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage106
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_
pairs=()
add() {  # LABEL RUN: the run's main-bank bundle
    [ -f "$D/causal/$2.npz" ] || { echo "missing bundle $2"; exit 1; }
    pairs+=("$1=$D/causal/$2.npz")
}
for s in 2 3 5; do add "m8_s$s" "${P}c8_20k_s$s"; done
for s in 6 10 11 12 13; do add "m8_s$s" "${P}c8_20k_a100_s$s"; done
for s in 66 67 68 69 70 71 72 73 74 75; do add "w10_s$s" "${P}c10_20k_a100_s$s"; done
for w in 16 24 32; do for s in 76 77 78 79 80; do add "w${w}_s$s" "${P}c${w}_20k_a100_s$s"; done; done
echo "$(date +%H:%M) stage 106 A0: ${#pairs[@]} codes"
nice -n 10 "$PY" "$S/adni_audit.py" bank "$S/bank.json" "${pairs[@]}"
nice -n 10 "$PY" "$S/adni_audit.py" read --bank "$S/bank.json" > "$S/bank_summary.txt"
echo "$(date +%H:%M) stage 106 A0 done"
