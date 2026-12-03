#!/bin/bash
# Stage 112 inside one Run:ai A100 (rules in HANDOFF section 6, written 2 Dec about 16:10, before any result; the user
# chose this route on 2 Dec about 16:20). No training. With stage112/adni_confounding.py and the PC's adni_anchors.py
# (the one stage 105 ran), copied beside this script:
#   - the three picks (16 units s2, 20 units s42, 32 units s1) get their untrained twins (GPU), as stage 105 built them;
#   - simulated confounding through stage 105's anchors and ADNIMERGE's covariates is estimated with every adjustment
#     set (CPU, 16 workers);
#   - the rules are read.
# The twins and ADNIMERGE's copy stay in adni/stage112/; score.json and s112.txt are aggregate reports.
#   bash out/burden_feasibility_20261102/stage112/job_s112.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage112
export PYTHONPATH=$D/stage112:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 THREADS=$1; }
mkdir -p "$O/logs" "$O/floors"
echo "$(date '+%F %T') stage 112 on $(hostname)"
for f in "$A/stage105/anchors.csv" "$O/ADNIMERGE_23Oct2024.csv" "$A/bank_n4_64/manifest.csv"; do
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
    floors+=("$name=$O/floors/$name.npz")
    charts+=("$A/stage90/$folder/charts")
done

threads 8
python "$D/stage112/adni_anchors.py" floor "$O/floors" "${runs[@]}"
echo "$(date '+%F %T') twins exported"

threads 1
python "$D/stage112/adni_confounding.py" score "$O/score.json" --anchors "$A/stage105/anchors.csv" \
    --adnimerge "$O/ADNIMERGE_23Oct2024.csv" --manifest "$A/bank_n4_64/manifest.csv" --codes "${codes[@]}" \
    --floors "${floors[@]}" --charts "${charts[@]}" --bank "$A/bank_n4_64" --jobs 16 > "$O/logs/score.log" 2>&1
echo "$(date '+%F %T') scored"
python "$D/stage112/adni_confounding.py" read "$O/score.json" > "$O/s112.txt" 2>&1
cat "$O/s112.txt"
echo "$(date '+%F %T') stage 112 DONE"
