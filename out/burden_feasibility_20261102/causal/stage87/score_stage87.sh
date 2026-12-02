#!/bin/bash
# Stage 87's scoring on the PC (rules in HANDOFF.md section 6), once all fifteen runs log DONE on the cluster: FETCH=1
# first copies their runs and logs back. Then bundles, pool_check.py detect, panel_check.py panel (cross-seed scores),
# the 10-unit codes charted at 6-9 units with certificates (two processes at a time on the GPU), section_check.py,
# style_audit.py on the 10-unit codes, and panel_check.py pipeline --stage 87 (rules S1 and S2).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage87
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
REMOTE=/nfs/home/nglazman/crl-2/multiview-crl/$D
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_sections4_abl_codebatch_predict1
declare -A SEEDS=([10]="56 57 58 59 60 61 62 63 64 65" [8]="56 57 58 59 60")
PAIRS=()
for units in 10 8; do
    for seed in ${SEEDS[$units]}; do
        n=${P}_c${units}_20k_a100_s$seed
        if [ "${FETCH:-0}" = 1 ] && [ ! -f "$D/runs/$n/model.pt" ]; then
            ssh -o BatchMode=yes aicheadnode "grep -qx DONE $REMOTE/logs/$n.log" || { echo "$n has not finished"; exit 1; }
            scp -rq -o BatchMode=yes "aicheadnode:$REMOTE/runs/$n" "$D/runs/"
            scp -q -o BatchMode=yes "aicheadnode:$REMOTE/logs/$n.log" "$D/logs/"
        fi
        grep -qx DONE "$D/logs/$n.log" || { echo "$n is not finished or not copied back"; exit 1; }
        if [ ! "$D/causal/$n.npz" -nt "$D/runs/$n/model.pt" ]; then
            echo "$(date +%H:%M) bundle $n"
            nice -n 10 "$PY" "$D/causal_bundle.py" "$D/runs/$n" "$D/causal/$n.npz" > "$S/bundle_c${units}_s$seed.log" 2>&1
        fi
        PAIRS+=("c${units}_scb_s$seed=$n")
    done
done
echo "$(date +%H:%M) pool_check detect"
"$PY" "$D/pool_check.py" detect "$S/detect.json" "${PAIRS[@]}" --subsets 3 > "$S/detect.txt" 2>&1
echo "$(date +%H:%M) panel_check panel"
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 \
    "$PY" "$D/panel_check.py" panel "$S/panel.json" --detect "$S/detect.json" > "$S/panel.txt" 2> "$S/panel.log"
chart() {  # WIDTH: every 10-unit code charted at WIDTH units
    local u=$1 runs=()
    for seed in ${SEEDS[10]}; do runs+=("u${u}_c10_scb_s$seed=${P}_c10_20k_a100_s$seed"); done
    OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 "$PY" "$D/chart_check.py" "$S/chart_c10_scb_u$u.json" \
        --units "$u" --certificate --runs "${runs[@]}" > "$S/chart_c10_scb_u$u.txt" 2>&1
}
echo "$(date +%H:%M) charts"
chart 6 &
chart 7 &
wait
chart 8 &
chart 9 &
wait
echo "$(date +%H:%M) section_check and style_audit"
"$PY" "$D/section_check.py" "$S/sections.json" --detect "$S/detect.json" > "$S/sections.txt" 2>&1
TEN=()
for seed in ${SEEDS[10]}; do TEN+=("$D/runs/${P}_c10_20k_a100_s$seed"); done
"$PY" "$D/style_audit.py" "$S/style_audit.json" "${TEN[@]}" > "$S/style_audit.txt" 2>&1
echo "$(date +%H:%M) pipeline and rules"
"$PY" "$D/panel_check.py" pipeline "$S/pipeline.json" --stage 87 --detect "$S/detect.json" --panel "$S/panel.json" \
    --charts "$S"/chart_c10_scb_u{6,7,8,9}.json | tee "$S/pipeline.txt"
echo "$(date +%H:%M) stage 87 scored"
