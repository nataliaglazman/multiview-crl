#!/bin/bash
# Stage 259's scoring on the PC (rules in causal/stage259/NOTES.md, written before the runs). The blocks must be back
# (wait.sh). It waits while another scoring runs on the PC. Bundles on the 1,000 test subjects; then one pool_check.py
# detect call (the linear reading) and one nonlinear_complete.py call (the non-linear reading) that hold the reference
# (n2k_sN, stage 76 B), stage 250's codes (at020k_sN) and every block asked for (atEEEk_sN); then summary.py (gates G1,
# G2 and G4, rule R259). The tools are stage 250's, unchanged.
#   bash causal/stage259/score.sh                               all nine blocks: the reading
#   ENDS="040 060" OUT=causal/stage259/interim bash causal/stage259/score.sh     some blocks, described only
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage259
OUT=${OUT:-$S}
[[ "$OUT" = /* || "$OUT" = out/* ]] || OUT=$D/$OUT
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
A=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_n20k_abl_codebatch_predict1_c8_20k_a100
C=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_a100
SEEDS=${SEEDS:-"6 7 8 9 10 11 12 13 14 15"}
ENDS=${ENDS:-"040 060 080 100 120 140 160 180 200"}
TOOLS='chart_check\.py|causal_bundle\.py|pool_check\.py|panel_check\.py|tabular_benchmark|section_complete\.py|backbone_chart\.py|nonlinear_complete\.py'
# only Python processes count: a shell whose command line merely names one of these tools is not a scoring
scoring_now() { grep -qE "$TOOLS" <<< "$(ps -C python,python3 -o args=)"; }
waited=0
while scoring_now; do
    if [ "$waited" -ge 180 ]; then echo "$(date +%H:%M) still busy after 3 hours; stopping"; exit 1; fi
    if [ "$waited" = 0 ]; then echo "$(date +%H:%M) another scoring is running on the PC; waiting"; fi
    sleep 300
    waited=$((waited + 5))
done
mkdir -p "$S/logs" "$OUT"
bash "$D/causal/stage250/scoring_view.sh"
pairs=()
codes=()
for s in $SEEDS; do
    for n in "${C}_s$s" "${A}_s$s"; do
        [ -f "$D/causal/$n.npz" ] || { echo "the bundle of $n is missing"; exit 1; }
    done
    pairs+=("n2k_s$s=${C}_s$s" "at020k_s$s=${A}_s$s")
    codes+=("n2k_s$s=$D/causal/${C}_s$s.npz" "at020k_s$s=$D/causal/${A}_s$s.npz")
    for e in $ENDS; do
        n=${A}_to${e}k_s$s
        grep -qax DONE "$D/logs/$n.log" || { echo "$n is not finished or not copied back"; exit 1; }
        if [ ! "$D/causal/$n.npz" -nt "$D/runs/$n/model.pt" ]; then
            echo "$(date +%H:%M) bundle s$s at ${e}k"
            nice -n 10 "$PY" "$D/causal_bundle.py" "$D/runs/$n" "$D/causal/$n.npz" > "$S/logs/bundle_${e}k_s$s.log" 2>&1
        fi
        pairs+=("at${e}k_s$s=$n")
        codes+=("at${e}k_s$s=$D/causal/$n.npz")
    done
done
echo "$(date +%H:%M) pool_check detect, ${#pairs[@]} codes (the linear reading)"
nice -n 10 "$PY" "$D/pool_check.py" detect "$OUT/detect.json" "${pairs[@]}" --subsets 3 > "$OUT/detect.txt" 2>&1
echo "$(date +%H:%M) stage 96's kernel readout, ${#codes[@]} codes (the non-linear reading)"
nice -n 10 "$PY" "$D/causal/stage96/nonlinear_complete.py" measure "$OUT/a.json" --refs "$D/causal/${C}_s6.npz" \
    --codes "${codes[@]}" > "$OUT/a.txt" 2>&1
echo "$(date +%H:%M) summary (gates and rule R259)"
"$PY" "$S/summary.py" "$OUT" | tee "$OUT/summary.txt"
echo "$(date +%H:%M) stage 259 scored into $OUT"
