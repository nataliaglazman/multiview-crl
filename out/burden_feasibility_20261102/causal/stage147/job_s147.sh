#!/bin/bash
# Stage 147 inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 7 Dec about 13:13, before any result): the
# contrastive-only content tested directly, with permutations, FDR and a spike-in power check, against every clinical label.
# leftover_tests.py beside this script, with its pinned modules; stage 146's copies of the user's tables in adni/stage146/tables/ (they stay
# there). Only score.json (aggregates) is meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage147/job_s147.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage147
export PYTHONPATH=$D/stage147:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 147 on $(hostname)"
python -c "import leftover_tests as L, more_labels, adni_anchors, added_value, code_to_code, name_content, adni_confounding, biomarker_graph
for m in (L, more_labels, adni_anchors, added_value, code_to_code, name_content, adni_confounding, biomarker_graph):
    assert m.__file__.endswith('/stage147/' + m.__name__ + '.py'), m.__file__
print('leftover_tests.py and its pinned modules, from stage147')"
python "$D/stage147/leftover_tests.py" score "$O/score.json" --exports "$A/stage131/exports" \
    --ae64 "$A/stage120/trained.npz" --ae16 "$A/stage115b_autoencoder/trained.npz" --scans "$A/stage105/anchors.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" --demographics "$A/stage112b/demographics.csv" \
    --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" \
    --tables "$A/stage146/tables" > "$O/logs/score.log" 2>&1
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/score.json"; then echo "score.json holds a subject ID"; exit 1; fi
echo "$(date '+%F %T') stage 147 DONE"
