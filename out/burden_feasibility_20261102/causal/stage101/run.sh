#!/bin/bash
# Stage 101 (rules in HANDOFF.md section 6, written before any result): R1's image features, R2's untrained-network
# export (the 8-unit s42 run's architecture at its init, pooled features), then gap_check.py check (G1-G3, summary.txt).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage101
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_
echo "$(date +%H:%M) stage 101: R1 image features"
[ -f "$S/ref_images.npz" ] || nice -n 10 "$PY" "$S/gap_check.py" images "$S/ref_images.npz"
echo "$(date +%H:%M) R2 untrained-network export"
[ -f "$S/ref_random.npz" ] || nice -n 10 "$PY" "$D/causal_bundle.py" "$D/runs/${P}c8_20k" "$S/ref_random.npz" \
    --untrained --features pooled
echo "$(date +%H:%M) gap check"
nice -n 10 "$PY" "$S/gap_check.py" check "$S/gap.json" > "$S/gap.log" 2>&1
echo "$(date +%H:%M) stage 101 done"
