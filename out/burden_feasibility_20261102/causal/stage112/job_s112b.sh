#!/bin/bash
# Stage 112b inside one Run:ai A100: stage 112's rules (HANDOFF section 6, written 2 Dec about 16:10) with its design
# failure fixed: the anchors standardized, and the covariates from ADNI's demographics and APOE tables (Jan 2026). No
# training. With stage112b/adni_confounding.py and the PC's adni_anchors.py, copied beside this script:
#   - stage 112's three untrained twins are reused (adni/stage112/floors);
#   - simulated confounding through stage 105's anchors and the tables' covariates is estimated with every adjustment
#     set (CPU, 16 workers);
#   - the rules are read.
# The tables' copies stay in adni/stage112b/; score.json and s112b.txt are aggregate reports.
#   bash out/burden_feasibility_20261102/stage112b/job_s112b.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage112b
F=$A/stage112/floors  # stage 112's twins, reused
export PYTHONPATH=$D/stage112b:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 THREADS=$1; }
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 112b on $(hostname)"
for f in "$A/stage105/anchors.csv" "$O/demographics.csv" "$O/apoe.csv" "$A/bank_n4_64/manifest.csv"; do
    test -f "$f" || { echo "missing $f"; exit 1; }
done
runs=()
codes=()
floors=()
charts=()
for pick in c2:16:2 c:20:42 c3:32:1; do
    IFS=: read -r folder units seed <<< "$pick"
    name=adni_codebatch_predict1_c${units}_20k_s$seed
    test -f "$A/stage90/$folder/exports/$name.npz" || { echo "missing export $name"; exit 1; }
    runs+=("$A/runs/$name")
    codes+=("$name=$A/stage90/$folder/exports/$name.npz")
    floors+=("$name=$F/$name.npz")
    charts+=("$A/stage90/$folder/charts")
done

threads 8
python "$D/stage112b/adni_anchors.py" floor "$F" "${runs[@]}"  # reuses the three twins
echo "$(date '+%F %T') twins ready"

threads 1
python "$D/stage112b/adni_confounding.py" score "$O/score.json" --anchors "$A/stage105/anchors.csv" \
    --tables "$O/demographics.csv" "$O/apoe.csv" --manifest "$A/bank_n4_64/manifest.csv" --codes "${codes[@]}" \
    --floors "${floors[@]}" --charts "${charts[@]}" --bank "$A/bank_n4_64" --jobs 16 > "$O/logs/score.log" 2>&1
echo "$(date '+%F %T') scored"
python "$D/stage112b/adni_confounding.py" read "$O/score.json" > "$O/s112b.txt" 2>&1
cat "$O/s112b.txt"
echo "$(date '+%F %T') stage 112b DONE"
