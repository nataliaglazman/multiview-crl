#!/bin/bash
# Stage 100's scoring on the PC (rules in HANDOFF section 6, written before the runs). Start it only after the other
# session says stage 99's scoring is done; it also waits while another scoring runs. The ten AnInfoNCE runs must be back
# (wait.sh). Bundles, then one pool_check.py detect with both arms (an8_sN: AnInfoNCE; c8_sN: stage 76 B's
# cosine-InfoNCE reference at the same seeds), then, described only, panel_check.py panel and stage 96's non-linear
# readout, then summary.py (rule G).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage100
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
A=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_aninfonce_c8_20k_a100
C=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_a100
SEEDS="6 7 8 9 10 11 12 13 14 15"
waited=0
while pgrep -f 'chart_check\.py|causal_bundle\.py|pool_check\.py|panel_check\.py|tabular_benchmark|section_complete\.py|backbone_chart\.py|nonlinear_complete\.py' > /dev/null; do
    if [ "$waited" -ge 180 ]; then echo "$(date +%H:%M) still busy after 3 hours; stopping"; exit 1; fi
    if [ "$waited" = 0 ]; then echo "$(date +%H:%M) another scoring is running on the PC; waiting"; fi
    sleep 300
    waited=$((waited + 5))
done
mkdir -p "$S/logs"
PAIRS=()
codes=()
for s in $SEEDS; do
    n=${A}_s$s
    grep -qx DONE "$D/logs/$n.log" || { echo "$n is not finished or not copied back"; exit 1; }
    if [ ! "$D/causal/$n.npz" -nt "$D/runs/$n/model.pt" ]; then
        echo "$(date +%H:%M) bundle s$s"
        nice -n 10 "$PY" "$D/causal_bundle.py" "$D/runs/$n" "$D/causal/$n.npz" > "$S/logs/bundle_s$s.log" 2>&1
    fi
    [ -f "$D/causal/${C}_s$s.npz" ] || { echo "the reference bundle for s$s is missing"; exit 1; }
    PAIRS+=("an8_s$s=$n" "c8_s$s=${C}_s$s")
    codes+=("an8_s$s=$D/causal/$n.npz" "c8_s$s=$D/causal/${C}_s$s.npz")
done
echo "$(date +%H:%M) pool_check detect, both arms"
nice -n 10 "$PY" "$D/pool_check.py" detect "$S/detect.json" "${PAIRS[@]}" --subsets 3 > "$S/detect.txt" 2>&1
echo "$(date +%H:%M) summary (rule G)"
"$PY" "$S/summary.py" "$S" | tee "$S/summary.txt"
echo "$(date +%H:%M) panel_check panel (described)"
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 10 \
    "$PY" "$D/panel_check.py" panel "$S/panel.json" --detect "$S/detect.json" > "$S/panel.txt" 2> "$S/panel.log"
echo "$(date +%H:%M) stage 96's non-linear readout (described)"
nice -n 10 "$PY" "$D/causal/stage96/nonlinear_complete.py" measure "$S/a.json" --refs "$D/causal/${C}_s6.npz" \
    --codes "${codes[@]}" > "$S/a.txt" 2>&1
"$PY" "$S/summary.py" "$S" > "$S/summary.txt"
echo "$(date +%H:%M) stage 100 scored"
