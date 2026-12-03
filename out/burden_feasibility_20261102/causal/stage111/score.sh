#!/bin/bash
# Stage 111's scoring on the PC (rules in HANDOFF section 6, written before the runs). The twenty Euclidean-loss runs
# must be back (wait.sh), and stage 110's plain runs must be bundled (its score.sh). It waits while another scoring
# runs on the PC. Bundles, then one pool_check.py detect with all four arms (euc8_sN: arm E; c8_sN: stage 76 B's recipe;
# peuc8_sN: arm EP; plain8_sN: stage 110's plain InfoNCE; all at the same seeds), then summary.py (rule L), then,
# described only, stage 96's non-linear readout on the new codes.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage111
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
E=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_euc_c8_20k_a100
EP=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_plain_euc_c8_20k_a100
C=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_a100
A=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_plain_c8_20k_a100
SEEDS="6 7 8 9 10 11 12 13 14 15"
waited=0
while pgrep -f 'chart_check\.py|causal_bundle\.py|pool_check\.py|panel_check\.py|tabular_benchmark|section_complete\.py|backbone_chart\.py|nonlinear_complete\.py|stage110/score\.sh' > /dev/null; do
    if [ "$waited" -ge 240 ]; then echo "$(date +%H:%M) still busy after 4 hours; stopping"; exit 1; fi
    if [ "$waited" = 0 ]; then echo "$(date +%H:%M) another scoring is running on the PC; waiting"; fi
    sleep 300
    waited=$((waited + 5))
done
mkdir -p "$S/logs"
PAIRS=()
codes=()
for s in $SEEDS; do
    for arm in "euc8:$E" "peuc8:$EP"; do
        label=${arm%%:*} n=${arm#*:}_s$s
        grep -qx DONE "$D/logs/$n.log" || { echo "$n is not finished or not copied back"; exit 1; }
        if [ ! "$D/causal/$n.npz" -nt "$D/runs/$n/model.pt" ]; then
            echo "$(date +%H:%M) bundle $label s$s"
            nice -n 10 "$PY" "$D/causal_bundle.py" "$D/runs/$n" "$D/causal/$n.npz" > "$S/logs/bundle_${label}_s$s.log" 2>&1
        fi
        codes+=("${label}_s$s=$D/causal/$n.npz")
    done
    for ref in "c8:$C" "plain8:$A"; do
        [ -f "$D/causal/${ref#*:}_s$s.npz" ] || { echo "the ${ref%%:*} reference bundle for s$s is missing"; exit 1; }
    done
    PAIRS+=("euc8_s$s=${E}_s$s" "c8_s$s=${C}_s$s" "peuc8_s$s=${EP}_s$s" "plain8_s$s=${A}_s$s")
done
echo "$(date +%H:%M) pool_check detect, all four arms"
nice -n 10 "$PY" "$D/pool_check.py" detect "$S/detect.json" "${PAIRS[@]}" --subsets 3 > "$S/detect.txt" 2>&1
echo "$(date +%H:%M) summary (rule L)"
"$PY" "$S/summary.py" "$S" | tee "$S/summary.txt"
echo "$(date +%H:%M) stage 96's non-linear readout on the new codes (described)"
nice -n 10 "$PY" "$D/causal/stage96/nonlinear_complete.py" measure "$S/a.json" --refs "$D/causal/${C}_s6.npz" \
    --codes "${codes[@]}" > "$S/a.txt" 2>&1
"$PY" "$S/summary.py" "$S" > "$S/summary.txt"
echo "$(date +%H:%M) stage 111 scored"
