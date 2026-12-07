#!/bin/bash
# Stage 122 inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 4 Dec about 11:30, before any result):
# stage 112b's confounding benchmark, unchanged (adni_confounding.py and adni_anchors.py as committed, copied beside
# this script), with the 64^3 (stage 120) and 16^3 (stage 115b follow-up) autoencoders' codes and their untrained
# versions added as adjustment sets. No training. Only score.json (aggregates) is meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage122/job.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage122
F=$A/stage112/floors  # stage 112's twins, as stage 112b used them
export PYTHONPATH=$D/stage122:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 THREADS=1
mkdir -p "$O/logs"
exec 9>"$O/job.lock"
flock -n 9
rm -f "$O/DONE"
echo "$(date '+%F %T') stage 122 on $(hostname)"
codes=()
floors=()
charts=()
for pick in c2:16:2 c:20:42 c3:32:1; do  # stage 112b's three picks
    IFS=: read -r folder units seed <<< "$pick"
    name=adni_codebatch_predict1_c${units}_20k_s$seed
    codes+=("$name=$A/stage90/$folder/exports/$name.npz")
    floors+=("$name=$F/$name.npz")
    charts+=("$A/stage90/$folder/charts")
done
python "$D/stage122/confounding_ae.py" score "$O/score.json" --anchors "$A/stage105/anchors.csv" \
    --tables "$A/stage112b/demographics.csv" "$A/stage112b/apoe.csv" --manifest "$A/bank_n4_64/manifest.csv" \
    --codes "${codes[@]}" --floors "${floors[@]}" --charts "${charts[@]}" --bank "$A/bank_n4_64" \
    --autoencoders "ae64=$A/stage120/trained.npz,$A/stage120/untrained.npz" \
    "ae16=$A/stage115b_autoencoder/trained.npz,$A/stage115b_autoencoder/untrained.npz" \
    --jobs 30 > "$O/logs/score.log" 2>&1
if grep -qE '[0-9]{3}_S_[0-9]{4}' "$O/score.json"; then echo "score.json holds a subject ID"; exit 1; fi
echo DONE > "$O/DONE"
echo "$(date '+%F %T') stage 122 DONE"
