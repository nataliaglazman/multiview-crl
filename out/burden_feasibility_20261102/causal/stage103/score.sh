#!/bin/bash
# Stage 103's scoring on the PC (rules in HANDOFF section 6, written before the run), by the paper-outline session at
# the user's request (2 Dec about 14:00, "Yes, score it"): copies the finished run and its log back, makes pseudo-runs at
# 250,000-400,000 (s103.py points; stage 93's 200,000-step control is the start), bundles them, makes one pool_check.py
# detect call, then s103.py summary (the rules).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage103
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
N=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_plus40k_plus60k_plus60k_plus20k_lr1e-4_plus200k_a100_s4
REMOTE=/nfs/home/nglazman/crl-2/multiview-crl/$D
waited=0
while pgrep -f 'chart_check\.py|causal_bundle\.py|pool_check\.py|panel_check\.py|tabular_benchmark|section_complete\.py|backbone_chart\.py|nonlinear_complete\.py' > /dev/null; do
    if [ "$waited" -ge 180 ]; then echo "$(date +%H:%M) still busy after 3 hours; stopping"; exit 1; fi
    if [ "$waited" = 0 ]; then echo "$(date +%H:%M) another scoring is running on the PC; waiting"; fi
    sleep 300
    waited=$((waited + 5))
done
if [ ! -f "$D/runs/$N/model.pt" ]; then
    ssh -o BatchMode=yes aicheadnode "grep -qx DONE $REMOTE/logs/$N.log" || { echo "$N has not finished"; exit 1; }
    echo "$(date +%H:%M) copying the run back"
    scp -rq -o BatchMode=yes "aicheadnode:$REMOTE/runs/$N" "$D/runs/"
    scp -q -o BatchMode=yes "aicheadnode:$REMOTE/logs/$N.log" "$D/logs/"
fi
grep -qx DONE "$D/logs/$N.log" || { echo "$N is not finished or not copied back"; exit 1; }
read -r -a PAIRS <<< "$("$PY" "$S/s103.py" points "$D/runs/$N")"
for pair in "${PAIRS[@]}"; do
    run=${pair#*=}
    name=$(basename "$run")
    if [ -f "$D/causal/$name.npz" ] && [ "$D/causal/$name.npz" -nt "$run/model.pt" ]; then continue; fi
    echo "$(date +%H:%M) bundle ${pair%%=*}"
    nice -n 10 "$PY" "$D/causal_bundle.py" "$run" "$D/causal/$name.npz" > "$S/bundle_${pair%%=*}.log" 2>&1
done
echo "$(date +%H:%M) pool_check detect into $S/detect.txt"
nice -n 10 "$PY" "$D/pool_check.py" detect "$S/detect.json" "${PAIRS[@]}" > "$S/detect.txt" 2>&1
"$PY" "$S/s103.py" summary "$S/detect.json" | tee "$S/summary.txt"
echo "$(date +%H:%M) stage 103 scored"
