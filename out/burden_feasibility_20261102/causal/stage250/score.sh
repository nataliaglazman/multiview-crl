#!/bin/bash
# Stage 250's scoring on the PC (rules in causal/stage250/NOTES.md, written before the runs). The ten new runs must be
# back (wait.sh). It waits while another scoring runs on the PC. Bundles on the 1,000 test subjects; then both arms in
# one pool_check.py detect call (the linear reading) and one nonlinear_complete.py call (the non-linear reading); then
# summary.py (rule R). n20k_sN: 20,000 training subjects; n2k_sN: stage 76 B's code at the same seed (the reference).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage250
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
A=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_n20k_abl_codebatch_predict1_c8_20k_a100
C=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_a100
SEEDS=${SEEDS:-"6 7 8 9 10 11 12 13 14 15"}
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
mkdir -p "$S/logs"
bash "$S/scoring_view.sh"
pairs=()
codes=()
for s in $SEEDS; do
    n=${A}_s$s
    grep -qx DONE "$D/logs/$n.log" || { echo "$n is not finished or not copied back"; exit 1; }
    if [ ! "$D/causal/$n.npz" -nt "$D/runs/$n/model.pt" ]; then
        echo "$(date +%H:%M) bundle s$s"
        nice -n 10 "$PY" "$D/causal_bundle.py" "$D/runs/$n" "$D/causal/$n.npz" > "$S/logs/bundle_s$s.log" 2>&1
    fi
    [ -f "$D/causal/${C}_s$s.npz" ] || { echo "the reference bundle for s$s is missing"; exit 1; }
    pairs+=("n20k_s$s=$n" "n2k_s$s=${C}_s$s")
    codes+=("n20k_s$s=$D/causal/$n.npz" "n2k_s$s=$D/causal/${C}_s$s.npz")
done
echo "$(date +%H:%M) pool_check detect, both arms (the linear reading)"
nice -n 10 "$PY" "$D/pool_check.py" detect "$S/detect.json" "${pairs[@]}" --subsets 3 > "$S/detect.txt" 2>&1
echo "$(date +%H:%M) stage 96's kernel readout, both arms (the non-linear reading)"
nice -n 10 "$PY" "$D/causal/stage96/nonlinear_complete.py" measure "$S/a.json" --refs "$D/causal/${C}_s6.npz" \
    --codes "${codes[@]}" > "$S/a.txt" 2>&1
echo "$(date +%H:%M) summary (rule R)"
"$PY" "$S/summary.py" "$S" | tee "$S/summary.txt"
echo "$(date +%H:%M) stage 250 scored"
