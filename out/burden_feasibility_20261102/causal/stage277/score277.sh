#!/bin/bash
# Stage 277's scoring on the PC (rules in causal/stage277/NOTES.md, written before the runs). The twenty E runs must have
# finished (train277.sh). It waits while another scoring runs on the PC (stage 250's check). Every E run is bundled on the
# 1,000 test subjects (trained, with the pool export for the top-1 description; and its untrained twin), then stage 96's
# measure, unchanged: E8 with R8 in one call (a8.json), E10 with R10 in another (a10.json), the twins in a third
# (floors.json); then describe277.py (described) and summary277.py (gates, rules A and B, the answer).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage277
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
BASE=$D:out/regional_pilot_20261028/shim:.
P=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_codebatch_predict0
R=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1
TOOLS='chart_check\.py|causal_bundle\.py|pool_check\.py|panel_check\.py|tabular_benchmark|section_complete\.py|backbone_chart\.py|nonlinear_complete\.py|style_audit\.py'
scoring_now() { grep -qE "$TOOLS" <<< "$(ps -C python,python3 -o args=)"; }
waited=0
while scoring_now; do
    if [ "$waited" -ge 180 ]; then echo "$(date +%H:%M) still busy after 3 hours; stopping"; exit 1; fi
    if [ "$waited" = 0 ]; then echo "$(date +%H:%M) another scoring is running on the PC; waiting"; fi
    sleep 300
    waited=$((waited + 5))
done
mkdir -p "$S/logs" "$S/pool"
e8=() e10=() floors=()
for units in 8 10; do
    if [ "$units" = 8 ]; then seeds="6 7 8 9 10 11 12 13 14 15"; else seeds="66 67 68 69 70 71 72 73 74 75"; fi
    for s in $seeds; do
        n=${P}_c${units}_20k_s$s
        grep -qx DONE "$D/logs/$n.log" || { echo "$n is not finished"; exit 1; }
        if [ ! "$D/causal/$n.npz" -nt "$D/runs/$n/model.pt" ]; then
            echo "$(date +%H:%M) bundle e${units}_s$s"
            PYTHONPATH=$D/causal/stage267:$BASE nice -n 10 "$PY" "$S/bundle277.py" "$D/runs/$n" "$D/causal/$n.npz" \
                --pool "$S/pool/$n.npz" > "$S/logs/bundle_e${units}_s$s.log" 2>&1
        fi
        if [ ! "$D/causal/$n.floor.npz" -nt "$D/runs/$n/model.pt" ]; then
            PYTHONPATH=$D/causal/stage267:$BASE nice -n 10 "$PY" "$S/bundle277.py" "$D/runs/$n" \
                "$D/causal/$n.floor.npz" --untrained > "$S/logs/floor_e${units}_s$s.log" 2>&1
        fi
        if [ "$units" = 8 ]; then e8+=("e8_s$s=$D/causal/$n.npz"); else e10+=("e10_s$s=$D/causal/$n.npz"); fi
        floors+=("f${units}_s$s=$D/causal/$n.floor.npz")
    done
done
r8=() r10=()
for s in 6 7 8 9 10 11 12 13 14 15; do r8+=("r8_s$s=$D/causal/${R}_c8_20k_a100_s$s.npz"); done
for s in 36 37 38 39 40 66 67 68 69 70 71 72 73 74 75; do r10+=("r10_s$s=$D/causal/${R}_c10_20k_a100_s$s.npz"); done
for pair in "${r8[@]}" "${r10[@]}"; do [ -f "${pair#*=}" ] || { echo "reference bundle ${pair#*=} is missing"; exit 1; }; done
M=$D/causal/stage96/nonlinear_complete.py
REF=$D/causal/${R}_c8_20k_a100_s6.npz
echo "$(date +%H:%M) stage 96's measure, E8 with R8"
PYTHONPATH=$BASE nice -n 10 "$PY" "$M" measure "$S/a8.json" --refs "$REF" --codes "${e8[@]}" "${r8[@]}" > "$S/a8.txt" 2>&1
echo "$(date +%H:%M) stage 96's measure, E10 with R10"
PYTHONPATH=$BASE nice -n 10 "$PY" "$M" measure "$S/a10.json" --refs "$REF" --codes "${e10[@]}" "${r10[@]}" > "$S/a10.txt" 2>&1
echo "$(date +%H:%M) stage 96's measure, the untrained twins"
PYTHONPATH=$BASE nice -n 10 "$PY" "$M" measure "$S/floors.json" --refs "$REF" --codes "${floors[@]}" > "$S/floors.txt" 2>&1
echo "$(date +%H:%M) summary (gates, rules A and B)"
PYTHONPATH=$BASE "$PY" "$S/summary277.py" "$S" --json "$S/summary.json" > "$S/summary.txt" 2>&1
echo "$(date +%H:%M) described checks"
PYTHONPATH=$BASE nice -n 10 "$PY" "$S/describe277.py" > "$S/describe.txt" 2>&1
echo "$(date +%H:%M) stage 277 scored"
