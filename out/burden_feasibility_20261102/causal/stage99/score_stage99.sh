#!/bin/bash
# Stage 99's scoring on the PC (rules in HANDOFF.md section 6, written before the runs), once all fifteen runs log DONE
# on the cluster: FETCH=1 first copies the runs and logs back. Then bundles, pool_check.py detect (the linear hold
# rule), each new code charted at 7 and 8 units (chart_check.py --certificate --save, labels s99_cW_f99_sN), stage
# 96's readouts, chart bundles, the causal benchmark with the reference codes, and summary.py (V1-V3).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage99
C=$D/causal/stage82/charts
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_
Q=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_sections4_abl_codebatch_predict1_
WIDTHS="16 24 32"
SEEDS="76 77 78 79 80"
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
for w in $WIDTHS; do
    for s in $SEEDS; do
        n=${P}c${w}_20k_a100_s$s
        if [ "${FETCH:-0}" = 1 ] && [ ! -f "$D/runs/$n/model.pt" ]; then
            ssh -o BatchMode=yes aicheadnode "grep -qx DONE $REMOTE/logs/$n.log" || { echo "$n has not finished"; exit 1; }
            scp -rq -o BatchMode=yes "aicheadnode:$REMOTE/runs/$n" "$D/runs/"
            scp -q -o BatchMode=yes "aicheadnode:$REMOTE/logs/$n.log" "$D/logs/"
        fi
        grep -qx DONE "$D/logs/$n.log" || { echo "$n is not finished or not copied back"; exit 1; }
        if [ ! "$D/causal/$n.npz" -nt "$D/runs/$n/model.pt" ]; then
            echo "$(date +%H:%M) bundle c$w s$s"
            nice -n 10 "$PY" "$D/causal_bundle.py" "$D/runs/$n" "$D/causal/$n.npz" > "$S/logs/bundle_c${w}_s$s.log" 2>&1
        fi
        PAIRS+=("c${w}_f99_s$s=$n")
    done
done
echo "$(date +%H:%M) pool_check detect"
nice -n 10 "$PY" "$D/pool_check.py" detect "$S/detect.json" "${PAIRS[@]}" > "$S/detect.txt" 2>&1
chart() {  # WIDTH: every new code charted at WIDTH units, saved as s99_cW_f99_sN_uWIDTH.npz
    local u=$1 runs=()
    for w in $WIDTHS; do for s in $SEEDS; do runs+=("s99_c${w}_f99_s$s=${P}c${w}_20k_a100_s$s"); done; done
    OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 nice -n 10 "$PY" "$D/chart_check.py" "$S/chart_u$u.json" \
        --units "$u" --certificate --save --runs "${runs[@]}" > "$S/chart_u$u.txt" 2>&1
}
echo "$(date +%H:%M) charts at 7 and 8 units"
chart 7 &
chart 8 &
wait
echo "$(date +%H:%M) readouts"
codes=()
for w in $WIDTHS; do
    for s in $SEEDS; do
        codes+=("w${w}_s$s=$D/causal/${P}c${w}_20k_a100_s$s.npz")
        for u in 7 8; do codes+=("c${u}w${w}_s$s=$C/s99_c${w}_f99_s${s}_u$u.npz"); done
    done
done
nice -n 10 "$PY" "$D/causal/stage96/nonlinear_complete.py" measure "$S/a.json" \
    --refs "$D/causal/${P}c10_20k_a100_s66.npz" "$D/causal/${Q}c11_20k_a100_s57.npz" --codes "${codes[@]}" > "$S/a.txt" 2>&1
echo "$(date +%H:%M) chart bundles and the causal benchmark"
triples=()
for w in $WIDTHS; do
    for s in $SEEDS; do
        for u in 7 8; do triples+=("c${u}w${w}_s$s=$C/s99_c${w}_f99_s${s}_u$u.npz=$D/causal/${P}c${w}_20k_a100_s$s.npz"); done
    done
done
"$PY" "$D/causal/stage95/chart_bundles.py" "$S/bundles" "${triples[@]}" > "$S/bundles.txt"
B=()
for w in $WIDTHS; do
    for s in $SEEDS; do
        B+=("w${w}_s$s=$D/causal/${P}c${w}_20k_a100_s$s.npz" "c7w${w}_s$s=$S/bundles/c7w${w}_s$s.npz"
            "c8w${w}_s$s=$S/bundles/c8w${w}_s$s.npz")
    done
done
for s in 66 67 68 69 70 71 72 73 74 75; do  # stage 97's 10-unit codes and their charts
    B+=("w10_s$s=$D/causal/${P}c10_20k_a100_s$s.npz" "c7w10_s$s=$D/causal/stage97/bundles/c7_s$s.npz"
        "c8w10_s$s=$D/causal/stage97/bundles/c8_s$s.npz")
done
for s in 42 3 4; do  # stage 74's 12- and 16-unit codes
    for w in 12 16; do B+=("o${w}_s$s=$D/causal/${P}c${w}_20k$([ "$s" = 42 ] || echo "_s$s").npz"); done
done
for s in 42 2 3 4 5; do B+=("m8_s$s=$D/causal/${P}c8_20k$([ "$s" = 42 ] || echo "_s$s").npz"); done  # stage 95's
for s in 6 7 8 9 10 11 12 13 14 15; do B+=("m8_s$s=$D/causal/${P}c8_20k_a100_s$s.npz"); done
nice -n 10 "$PY" -m eval.causal.tabular_benchmark --view each --learner rbf --effects-only --bundles "${B[@]}" \
    --out "$S/tabular_rbf.json" > "$S/tabular_rbf.txt" 2>&1
nice -n 10 "$PY" -m eval.causal.tabular_benchmark --view each --effects-only --bundles "${B[@]}" \
    --out "$S/tabular_linear.json" > "$S/tabular_linear.txt" 2>&1
nice -n 10 "$PY" -m eval.causal.tabular_benchmark --view each --decoder rbf --bundles "${B[@]}" \
    --out "$S/tabular_rbfdecoder.json" > "$S/tabular_rbfdecoder.txt" 2>&1
echo "$(date +%H:%M) summary"
"$PY" "$S/summary.py" "$S" | tee "$S/summary.txt"
echo "$(date +%H:%M) stage 99 scored"
