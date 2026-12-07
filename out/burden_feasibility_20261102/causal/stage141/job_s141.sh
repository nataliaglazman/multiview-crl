#!/bin/bash
# Stage 141 part B inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 7 Dec about 09:00, before any
# result): what each ADNI code predicts of the other. The targets are stage 90 C's 20-unit codes, seeds 42, 1 and 2
# (stage 131's 3 mm exports), and the predictors the 64³ and 16³ autoencoders, with the picks, charts, twins and the
# image described: code_to_code.py beside this script with stage 139's pinned adni_anchors.py. Only score.json
# (aggregates) is meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage141/job_s141.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage141
F=$A/stage112/floors
X=$A/stage131/exports
export PYTHONPATH=$D/stage141:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
mkdir -p "$O/logs" "$O/charts"
echo "$(date '+%F %T') stage 141 on $(hostname)"
python -c "import adni_anchors as A, code_to_code as T
for m in (A, T):
    assert m.__file__.endswith('/stage141/' + m.__name__ + '.py'), m.__file__
print('the pinned adni_anchors.py and code_to_code.py, from stage141')"
P=adni_codebatch_predict1
codes=("${P}_c20_20k_s42=$X/${P}_c20_20k_s42.npz" "${P}_c20_20k_s1=$X/${P}_c20_20k_s1.npz"
       "${P}_c20_20k_s2=$X/${P}_c20_20k_s2.npz" "${P}_c16_20k_s2=$A/stage90/c2/exports/${P}_c16_20k_s2.npz"
       "${P}_c32_20k_s1=$A/stage90/c3/exports/${P}_c32_20k_s1.npz"
       "ae64=$A/stage120/trained.npz" "ae16=$A/stage115b_autoencoder/trained.npz")
floors=("${P}_c20_20k_s42=$F/${P}_c20_20k_s42.npz" "${P}_c16_20k_s2=$F/${P}_c16_20k_s2.npz"
        "${P}_c32_20k_s1=$F/${P}_c32_20k_s1.npz"
        "ae64=$A/stage120/untrained.npz" "ae16=$A/stage115b_autoencoder/untrained.npz")
for chart in c2/charts/${P}_c16_20k_s2_u11 c/charts/${P}_c20_20k_s42_u14 c3/charts/${P}_c32_20k_s1_u24; do
    test -f "$A/stage90/$chart.npz" || { echo "missing $A/stage90/$chart.npz"; exit 1; }
    ln -sf "$(realpath "$A/stage90/$chart.npz")" "$O/charts/"
done
python "$D/stage141/code_to_code.py" adni "$O/score.json" --codes "${codes[@]}" --floors "${floors[@]}" \
    --charts "$O/charts" --bank "$A/bank_n4_64" > "$O/logs/score.log" 2>&1
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/score.json"; then echo "score.json holds a subject ID"; exit 1; fi
echo "$(date '+%F %T') stage 141 DONE"
