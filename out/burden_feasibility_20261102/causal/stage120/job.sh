#!/bin/bash
# Stage 120 inside one Run:ai A100 job (rules in HANDOFF section 6, written 4 Dec about 10:00, before any result): the
# stage 115b follow-up's 14-unit autoencoder at full resolution (64^3), then the follow-up's compare.py on its codes
# (read-only, unchanged), then the figure. Only graphs.csv, training.json and the figure's summary.json and images.npz
# are meant to leave the cluster; each text file is checked for subject IDs before DONE.
#   bash out/burden_feasibility_20261102/stage120/job.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage120
S=$D/stage120
F=$D/stage115b_autoencoder  # the follow-up's compare.py
B=$A/stage115
name=adni_codebatch_predict1_c20_20k_s42
mkdir -p "$O"
exec 9>"$O/job.lock"
flock -n 9
rm -f "$O/DONE"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$B/vendor_b:$D/stage115:$D/stage112b:$D/stage105:$D/stage90:$D:out/regional_pilot_20261028/shim:.
echo "$(date '+%F %T') stage 120 on $(hostname)"
python -c "import numpy, torch; print('numpy', numpy.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"
if [[ ! -s $O/training.json ]]; then
    OMP_NUM_THREADS=8 python "$S/train.py" "$A/bank_n4_64" "$O" --device cuda
fi
echo "$(date '+%F %T') compare"
python3.12 "$F/compare.py" "$O/graphs.json" "$O/trained.npz" "$O/untrained.npz" \
    "$B/blocks.json" "$A/stage90/c/exports/$name.npz" "$A/stage90/c/charts/${name}_u14.npz" \
    --scans "$A/stage105/anchors.csv" --manifest "$A/bank_n4_64/manifest.csv" \
    --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" \
    --plasma "$B/upenn_plasma.csv" --mmse "$B/mmse.csv" --jobs 30
echo "$(date '+%F %T') figure"
OMP_NUM_THREADS=16 python "$S/render.py" "$A/bank_n4_64" "$O" "$O/images" --train-dir "$S"
for f in "$O/graphs.csv" "$O/training.json" "$O/images/summary.json"; do
    if grep -qE '[0-9]{3}_S_[0-9]{4}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
echo DONE > "$O/DONE"
echo "$(date '+%F %T') stage 120 DONE"
