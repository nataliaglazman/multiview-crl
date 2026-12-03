#!/bin/bash
# Run from the cluster checkout root using the existing Stage 115b environment.
set -euo pipefail
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage115b_autoencoder
S=$D/stage115b_autoencoder
B=$A/stage115
name=adni_codebatch_predict1_c20_20k_s42
mkdir -p "$O"
exec 9>"$O/job.lock"
flock -n 9
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$B/vendor_b:$D/stage115:$D/stage112b:$D/stage105:$D/stage90:$D:out/regional_pilot_20261028/shim:.
if [[ ! -s $O/training.json ]]; then
    python "$S/train.py" "$A/bank_n4_64" "$O" --device cuda
fi
python3.12 "$S/compare.py" "$O/graphs.json" "$O/trained.npz" "$O/untrained.npz" \
    "$B/blocks.json" "$A/stage90/c/exports/$name.npz" "$A/stage90/c/charts/${name}_u14.npz" \
    --scans "$A/stage105/anchors.csv" --manifest "$A/bank_n4_64/manifest.csv" \
    --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" \
    --plasma "$B/upenn_plasma.csv" --mmse "$B/mmse.csv"
