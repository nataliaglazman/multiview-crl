#!/bin/bash
# Stage 115, described (3 Dec about 12:00, after the read, for the user's figure): the full-sample PC graphs with every
# edge, the edges among image units included (score only counted those). Same inputs, settings and code path as
# job_s115.sh, without the resamples; PC on the full sample is deterministic, so the edges touching a tabular node
# must equal graphs.json's. Only full_graphs.json (graph structure, no subject data) is meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage115/job_s115_full.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage115
F=$A/stage112/floors
PY=python3.12
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 115 full graphs on $(hostname)"
rm -rf "$O/vendor"
$PY -m pip install --quiet --no-index --no-deps --disable-pip-version-check --target "$O/vendor" "$D/stage115"/wheels/*.whl
export PYTHONPATH=$O/vendor:$D/stage115:$D/stage112b:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
codes=()
floors=()
charts=()
for pick in c2:16:2:11 c:20:42:14; do
    IFS=: read -r folder units seed width <<< "$pick"
    name=adni_codebatch_predict1_c${units}_20k_s$seed
    codes+=("$name=$A/stage90/$folder/exports/$name.npz")
    floors+=("$name=$F/$name.npz")
    charts+=("$name=$A/stage90/$folder/charts/${name}_u$width.npz")
done
$PY "$D/stage115/biomarker_graph.py" full "$O/full_graphs.json" --scans "$A/stage105/anchors.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" --demographics "$A/stage112b/demographics.csv" \
    --apoe "$A/stage112b/apoe.csv" --plasma "$O/upenn_plasma.csv" --mmse "$O/mmse.csv" --codes "${codes[@]}" \
    --floors "${floors[@]}" --charts "${charts[@]}" --jobs 16 > "$O/logs/full.log" 2>&1
echo "$(date '+%F %T') stage 115 full graphs DONE"
