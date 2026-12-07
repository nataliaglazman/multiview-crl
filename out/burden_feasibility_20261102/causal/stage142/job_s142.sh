#!/bin/bash
# Stage 142 part B inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 7 Dec about 09:00, before any
# result): does the method's 14-unit chart predict what each autoencoder's prediction of a clinical target leaves, and
# the reverse? added_value.py beside this script, with stage 139's pinned adni_anchors.py and adni_confounding.py and
# stage 117's committed biomarker_graph.py. Only score.json (aggregates) is meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage142/job_s142.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage142
export PYTHONPATH=$D/stage142:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
mkdir -p "$O/logs" "$O/charts"
echo "$(date '+%F %T') stage 142 on $(hostname)"
python -c "import adni_anchors as A, adni_confounding as K, biomarker_graph as G, added_value as V
for m in (A, K, G, V):
    assert m.__file__.endswith('/stage142/' + m.__name__ + '.py'), m.__file__
assert G.A is A and G.K is K
print('the pinned adni_anchors.py, adni_confounding.py and biomarker_graph.py, and added_value.py, from stage142')"
P=adni_codebatch_predict1
chart=$A/stage90/c/charts/${P}_c20_20k_s42_u14.npz
test -f "$chart" || { echo "missing $chart"; exit 1; }
ln -sf "$(realpath "$chart")" "$O/charts/"
python "$D/stage142/added_value.py" adni "$O/score.json" \
    --codes "${P}_c20_20k_s42=$A/stage90/c/exports/${P}_c20_20k_s42.npz" "ae64=$A/stage120/trained.npz" \
    "ae16=$A/stage115b_autoencoder/trained.npz" --charts "$O/charts" --scans "$A/stage105/anchors.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" --demographics "$A/stage112b/demographics.csv" \
    --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" \
    > "$O/logs/score.log" 2>&1
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/score.json"; then echo "score.json holds a subject ID"; exit 1; fi
echo "$(date '+%F %T') stage 142 DONE"
