#!/bin/bash
# Stage 93's scoring on the PC (rules in HANDOFF.md section 6), once all three runs log DONE on the cluster: FETCH=1
# first copies the runs and logs back. Then a pseudo-run per kept checkpoint (lr_check.py points; stage 86b's
# 180,000-step point as the shared start), bundles, pool_check.py detect, and lr_check.py summary.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage93
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_plus40k_plus60k_plus60k
REMOTE=/nfs/home/nglazman/crl-2/multiview-crl/$D
# One heavy scoring at a time on the PC: wait (at most 3 hours) while another scoring or chart runs.
waited=0
while pgrep -f 'chart_check\.py|causal_bundle\.py|pool_check\.py|panel_check\.py|tabular_benchmark|section_complete\.py|backbone_chart\.py' > /dev/null; do
    if [ "$waited" -ge 180 ]; then echo "$(date +%H:%M) still busy after 3 hours; scoring anyway"; break; fi
    if [ "$waited" = 0 ]; then echo "$(date +%H:%M) another scoring is running on the PC; waiting"; fi
    sleep 300
    waited=$((waited + 5))
done
RUNS=()
for lr in 1e-4 3e-4 1e-3; do
    n=${P}_plus20k_lr${lr}_a100_s4
    if [ "${FETCH:-0}" = 1 ] && [ ! -f "$D/runs/$n/model.pt" ]; then
        ssh -o BatchMode=yes aicheadnode "grep -qx DONE $REMOTE/logs/$n.log" || { echo "$n has not finished"; exit 1; }
        scp -rq -o BatchMode=yes "aicheadnode:$REMOTE/runs/$n" "$D/runs/"
        scp -q -o BatchMode=yes "aicheadnode:$REMOTE/logs/$n.log" "$D/logs/"
    fi
    grep -qx DONE "$D/logs/$n.log" || { echo "$n is not finished or not copied back"; exit 1; }
    RUNS+=("$D/runs/$n")
done
read -r -a PAIRS <<< "$("$PY" "$S/lr_check.py" points "${RUNS[@]}")"
for pair in "${PAIRS[@]}"; do
    run=${pair#*=}
    name=$(basename "$run")
    if [ -f "$D/causal/$name.npz" ] && [ "$D/causal/$name.npz" -nt "$run/model.pt" ]; then continue; fi
    echo "$(date +%H:%M) bundle $name"
    nice -n 10 "$PY" "$D/causal_bundle.py" "$run" "$D/causal/$name.npz" > "$S/bundle_$name.log" 2>&1
done
echo "$(date +%H:%M) pool_check detect into $S/detect.txt"
nice -n 10 "$PY" "$D/pool_check.py" detect "$S/detect.json" "${PAIRS[@]}" > "$S/detect.txt" 2>&1
"$PY" "$S/lr_check.py" summary "$S/detect.json" | tee "$S/summary.txt"
