#!/bin/bash
# Stage 97's scoring on the PC (rules in HANDOFF.md section 6, written before the runs), once all ten runs log DONE on
# the cluster: FETCH=1 first copies the runs and logs back. Then bundles, pool_check.py detect (the linear hold rule),
# panel_check.py panel (cross-seed scores), every wide code charted at 6, 7 and 8 units (chart_check.py --certificate
# --save, labels s97_c10_f97_sN), stage 96's readouts, chart bundles, the causal benchmark, and summary.py (F1-F7).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage97
C=$D/causal/stage82/charts
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c10_20k_a100
Q=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_sections4_abl_codebatch_predict1_
SEEDS="66 67 68 69 70 71 72 73 74 75"
REMOTE=/nfs/home/nglazman/crl-2/multiview-crl/$D
# One heavy scoring at a time on the PC: wait (at most 3 hours) while another scoring or chart runs.
waited=0
while pgrep -f 'chart_check\.py|causal_bundle\.py|pool_check\.py|panel_check\.py|tabular_benchmark|section_complete\.py|backbone_chart\.py' > /dev/null; do
    if [ "$waited" -ge 180 ]; then echo "$(date +%H:%M) still busy after 3 hours; scoring anyway"; break; fi
    if [ "$waited" = 0 ]; then echo "$(date +%H:%M) another scoring is running on the PC; waiting"; fi
    sleep 300
    waited=$((waited + 5))
done
mkdir -p "$S/logs" "$S/bundles"
PAIRS=()
for s in $SEEDS; do
    n=${P}_s$s
    if [ "${FETCH:-0}" = 1 ] && [ ! -f "$D/runs/$n/model.pt" ]; then
        ssh -o BatchMode=yes aicheadnode "grep -qx DONE $REMOTE/logs/$n.log" || { echo "$n has not finished"; exit 1; }
        scp -rq -o BatchMode=yes "aicheadnode:$REMOTE/runs/$n" "$D/runs/"
        scp -q -o BatchMode=yes "aicheadnode:$REMOTE/logs/$n.log" "$D/logs/"
    fi
    grep -qx DONE "$D/logs/$n.log" || { echo "$n is not finished or not copied back"; exit 1; }
    if [ ! "$D/causal/$n.npz" -nt "$D/runs/$n/model.pt" ]; then
        echo "$(date +%H:%M) bundle s$s"
        nice -n 10 "$PY" "$D/causal_bundle.py" "$D/runs/$n" "$D/causal/$n.npz" > "$S/logs/bundle_s$s.log" 2>&1
    fi
    PAIRS+=("c10_f97_s$s=$n")
done
echo "$(date +%H:%M) pool_check detect"
nice -n 10 "$PY" "$D/pool_check.py" detect "$S/detect.json" "${PAIRS[@]}" --subsets 3 > "$S/detect.txt" 2>&1
echo "$(date +%H:%M) panel_check panel"
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 10 \
    "$PY" "$D/panel_check.py" panel "$S/panel.json" --detect "$S/detect.json" > "$S/panel.txt" 2> "$S/panel.log"
chart() {  # WIDTH: every wide code charted at WIDTH units, saved as s97_c10_f97_sN_uWIDTH.npz
    local u=$1 runs=()
    for s in $SEEDS; do runs+=("s97_c10_f97_s$s=${P}_s$s"); done
    OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 nice -n 10 "$PY" "$D/chart_check.py" "$S/chart_u$u.json" \
        --units "$u" --certificate --save --runs "${runs[@]}" > "$S/chart_u$u.txt" 2>&1
}
echo "$(date +%H:%M) charts at 7 and 8 units, then 6"
chart 7 &
chart 8 &
wait
chart 6
echo "$(date +%H:%M) readouts"
codes=()
for s in $SEEDS; do
    codes+=("w10_s$s=$D/causal/${P}_s$s.npz" "c7_s$s=$C/s97_c10_f97_s${s}_u7.npz" "c8_s$s=$C/s97_c10_f97_s${s}_u8.npz")
done
nice -n 10 "$PY" "$D/causal/stage96/nonlinear_complete.py" measure "$S/a.json" \
    --refs "$D/causal/${P}_s66.npz" "$D/causal/${Q}c11_20k_a100_s57.npz" --codes "${codes[@]}" > "$S/a.txt" 2>&1
echo "$(date +%H:%M) chart bundles and the causal benchmark"
triples=()
for s in $SEEDS; do
    for u in 7 8; do triples+=("c${u}_s$s=$C/s97_c10_f97_s${s}_u$u.npz=$D/causal/${P}_s$s.npz"); done
done
"$PY" "$D/causal/stage95/chart_bundles.py" "$S/bundles" "${triples[@]}" > "$S/bundles.txt"
B=()
for s in $SEEDS; do B+=("p10_s$s=$D/causal/${P}_s$s.npz" "c7_s$s=$S/bundles/c7_s$s.npz" "c8_s$s=$S/bundles/c8_s$s.npz"); done
nice -n 10 "$PY" -m eval.causal.tabular_benchmark --view each --learner rbf --effects-only --bundles "${B[@]}" \
    --out "$S/tabular_rbf.json" > "$S/tabular_rbf.txt" 2>&1
nice -n 10 "$PY" -m eval.causal.tabular_benchmark --view each --decoder rbf --bundles "${B[@]}" \
    --out "$S/tabular_rbfdecoder.json" > "$S/tabular_rbfdecoder.txt" 2>&1
nice -n 10 "$PY" -m eval.causal.tabular_benchmark --view each --bundles "${B[@]}" \
    --out "$S/tabular.json" > "$S/tabular.txt" 2>&1
echo "$(date +%H:%M) summary"
"$PY" "$S/summary.py" "$S" | tee "$S/summary.txt"
echo "$(date +%H:%M) stage 97 scored"
