#!/bin/bash
# Stage 102 (rules in HANDOFF.md section 6, written before any result): verify the rebuilt residual pipeline, export
# every code onto the independent-factor bank through the frozen pipeline (shift_export.py), then shift_check.py
# (holding, frozen readouts, the chart refits, K1-K4, summary.txt). Stage 99's codes are read when their runs and
# bundles exist. Exports already made are kept.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage102
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_
mkdir -p "$S/codes" "$S/charts"
echo "$(date +%H:%M) stage 102: verify the rebuilt residual pipeline"
nice -n 10 "$PY" "$S/shift_export.py" --verify
pairs=()
add() {  # LABEL RUN: export RUN's code when it and its main-bank bundle exist and the export does not
    [ -f "$D/runs/$2/model.pt" ] && [ -f "$D/causal/$2.npz" ] || return 0
    [ -f "$S/codes/$1.npz" ] || pairs+=("$D/runs/$2=$S/codes/$1.npz")
}
add m8_s42 "${P}c8_20k"
for s in 2 3 4 5; do add "m8_s$s" "${P}c8_20k_s$s"; done
for s in 6 7 8 9 10 11 12 13 14 15; do add "m8_s$s" "${P}c8_20k_a100_s$s"; done
for s in 66 67 68 69 70 71 72 73 74 75; do add "w10_s$s" "${P}c10_20k_a100_s$s"; done
for w in 16 24 32; do for s in 76 77 78 79 80; do add "w${w}_s$s" "${P}c${w}_20k_a100_s$s"; done; done
echo "$(date +%H:%M) exports: ${#pairs[@]}"
if [ "${#pairs[@]}" -gt 0 ]; then nice -n 10 "$PY" "$S/shift_export.py" "${pairs[@]}" > "$S/export.log" 2>&1; fi
echo "$(date +%H:%M) shift check"
nice -n 10 "$PY" "$S/shift_check.py" "$S/shift.json" > "$S/check.log" 2>&1
echo "$(date +%H:%M) stage 102 done"
