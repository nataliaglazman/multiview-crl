#!/bin/bash
# Stage 92 A's scoring on the PC (rules in HANDOFF section 6, written 30 Nov before any of its runs), once all ten runs
# log DONE on the cluster; FETCH=1 first copies their runs and logs back. Then, as stage 87's scoring:
#   - bundles and pool_check.py detect (holds);
#   - panel_check.py panel (cross-seed scores);
#   - the codes charted at 7-10 units with certificates and saved chart codes (two at a time on the GPU);
#   - section_complete.py (rules A1 and A2, and S11cb against S10cb seed by seed): a.txt.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage92
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
REMOTE=/nfs/home/nglazman/crl-2/multiview-crl/$D
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_sections4_abl_codebatch_predict1_c11_20k_a100
SEEDS="56 57 58 59 60 61 62 63 64 65"
mkdir -p "$S/logs"
PAIRS=()
for seed in $SEEDS; do
    n=${P}_s$seed
    if [ "${FETCH:-0}" = 1 ] && [ ! -f "$D/runs/$n/model.pt" ]; then
        ssh -o BatchMode=yes aicheadnode "grep -qx DONE $REMOTE/logs/$n.log" || { echo "$n has not finished"; exit 1; }
        scp -rq -o BatchMode=yes "aicheadnode:$REMOTE/runs/$n" "$D/runs/"
        scp -q -o BatchMode=yes "aicheadnode:$REMOTE/logs/$n.log" "$D/logs/"
    fi
    grep -qx DONE "$D/logs/$n.log" || { echo "$n is not finished or not copied back"; exit 1; }
    if [ ! "$D/causal/$n.npz" -nt "$D/runs/$n/model.pt" ]; then
        echo "$(date +%H:%M) bundle $n"
        nice -n 10 "$PY" "$D/causal_bundle.py" "$D/runs/$n" "$D/causal/$n.npz" > "$S/logs/bundle_s$seed.log" 2>&1
    fi
    PAIRS+=("c11_scb_s$seed=$n")
done
echo "$(date +%H:%M) pool_check detect"
"$PY" "$D/pool_check.py" detect "$S/detect.json" "${PAIRS[@]}" --subsets 3 > "$S/detect.txt" 2>&1
echo "$(date +%H:%M) panel_check panel"
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 \
    "$PY" "$D/panel_check.py" panel "$S/panel.json" --detect "$S/detect.json" > "$S/panel.txt" 2> "$S/logs/panel.log"
chart() {  # WIDTH: every 11-unit code charted at WIDTH units, its chart codes saved for the section
    local u=$1 runs=()
    for seed in $SEEDS; do runs+=("u${u}_c11_scb_s$seed=${P}_s$seed"); done
    OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 "$PY" "$D/chart_check.py" "$S/chart_c11_scb_u$u.json" \
        --units "$u" --certificate --save --runs "${runs[@]}" > "$S/chart_c11_scb_u$u.txt" 2>&1
}
echo "$(date +%H:%M) charts"
chart 7 &
chart 8 &
wait
chart 9 &
chart 10 &
wait
echo "$(date +%H:%M) section_complete: rules A1 and A2"
"$PY" "$D/section_complete.py" "$S/section_complete.json" --detect "$S/detect.json" \
    --charts "$S"/chart_c11_scb_u{7,8,9,10}.json --cell c11_scb \
    --compare "$D/causal/stage87/detect.json" "$D/causal/stage91/scores.json" > "$S/a.txt" 2>&1
cat "$S/a.txt"
echo "$(date +%H:%M) stage 92 A scored"
