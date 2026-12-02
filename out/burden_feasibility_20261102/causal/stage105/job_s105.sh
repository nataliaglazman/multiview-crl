#!/bin/bash
# Stage 105 inside one Run:ai A100: FreeSurfer anchors on ADNI (rules in HANDOFF section 6, written 1 Dec before any
# result). No training. With stage105/adni_anchors.py, and stage90's copies of panel_check, pool_check and chart_check:
#   - each of stage 90's nine codes gets its untrained twin (GPU);
#   - every code, twin, saved chart and the image summary is scored against the anchors (CPU), on the kept subjects
#     whose two scans the table and the manifest agree on;
#   - the rules are read.
# The anchor table and the twins stay in adni/stage105/; score.json and s105.txt are aggregate reports.
#   bash out/burden_feasibility_20261102/stage105/job_s105.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage105
export PYTHONPATH=$D/stage105:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 THREADS=$1; }
mkdir -p "$O/logs" "$O/floors"
echo "$(date '+%F %T') stage 105 on $(hostname)"
test -f "$O/anchors.csv" || { echo "no anchor table at $O/anchors.csv"; exit 1; }
runs=()
codes=()
floors=()
charts=()
for pass in c2:16 c:20 c3:32; do
    folder=${pass%%:*}
    units=${pass##*:}
    for seed in 42 1 2; do
        name=adni_codebatch_predict1_c${units}_20k_s$seed
        test -f "$A/stage90/$folder/exports/$name.npz" || { echo "missing export $name"; exit 1; }
        runs+=("$A/runs/$name")
        codes+=("$name=$A/stage90/$folder/exports/$name.npz")
        floors+=("$name=$O/floors/$name.npz")
    done
    charts+=("$A/stage90/$folder/charts")
done

threads 8
python "$D/stage105/adni_anchors.py" floor "$O/floors" "${runs[@]}"
echo "$(date '+%F %T') twins exported"

threads 16
python "$D/stage105/adni_anchors.py" score "$O/score.json" --anchors "$O/anchors.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" --codes "${codes[@]}" --floors "${floors[@]}" --charts "${charts[@]}" \
    --bank "$A/bank_n4_64" > "$O/logs/score.log" 2>&1
echo "$(date '+%F %T') scored"
python "$D/stage105/adni_anchors.py" read "$O/score.json" > "$O/s105.txt" 2>&1
cat "$O/s105.txt"
echo "$(date '+%F %T') stage 105 DONE"
