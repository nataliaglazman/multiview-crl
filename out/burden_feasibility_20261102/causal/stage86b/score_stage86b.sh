#!/bin/bash
# Stage 86b's scoring on the PC (rules in HANDOFF.md section 6), once the run logs DONE on the cluster: FETCH=1 first
# copies its run and log back. Then a pseudo-run per kept checkpoint (continue_check.py points --stage 86b; stage 86's
# 120,000-step pseudo-run as the start), bundles, pool_check.py detect, and continue_check.py summary --stage 86b.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage86b
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
n=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_plus40k_plus60k_plus60k_a100_s4
REMOTE=/nfs/home/nglazman/crl-2/multiview-crl/$D
# One heavy scoring at a time on the PC: wait (at most 3 hours) while stage 92 A's scoring, or any bundle, detect, panel
# or chart process, is running.
waited=0
while pgrep -f 'stage92/score_a\.sh|causal_bundle\.py|pool_check\.py|panel_check\.py|chart_check\.py' > /dev/null; do
    if [ "$waited" -ge 180 ]; then echo "$(date +%H:%M) still busy after 3 hours; scoring anyway"; break; fi
    if [ "$waited" = 0 ]; then echo "$(date +%H:%M) another scoring is running on the PC; waiting"; fi
    sleep 300
    waited=$((waited + 5))
done
if [ "${FETCH:-0}" = 1 ] && [ ! -f "$D/runs/$n/model.pt" ]; then
    ssh -o BatchMode=yes aicheadnode "grep -qx DONE $REMOTE/logs/$n.log" || { echo "$n has not finished"; exit 1; }
    scp -rq -o BatchMode=yes "aicheadnode:$REMOTE/runs/$n" "$D/runs/"
    scp -q -o BatchMode=yes "aicheadnode:$REMOTE/logs/$n.log" "$D/logs/"
fi
grep -qx DONE "$D/logs/$n.log" || { echo "$n is not finished or not copied back"; exit 1; }
read -r -a PAIRS <<< "$("$PY" "$D/continue_check.py" points --stage 86b "$D/runs/$n")"
for pair in "${PAIRS[@]}"; do
    run=${pair#*=}
    name=$(basename "$run")
    if [ -f "$D/causal/$name.npz" ] && [ "$D/causal/$name.npz" -nt "$run/model.pt" ]; then continue; fi
    echo "$(date +%H:%M) bundle $name"
    nice -n 10 "$PY" "$D/causal_bundle.py" "$run" "$D/causal/$name.npz" > "$S/bundle_$name.log" 2>&1
done
echo "$(date +%H:%M) pool_check detect into $S/detect.txt"
nice -n 10 "$PY" "$D/pool_check.py" detect "$S/detect.json" "${PAIRS[@]}" > "$S/detect.txt" 2>&1
"$PY" "$D/continue_check.py" summary --stage 86b "$S/detect.json" | tee "$S/summary.txt"
