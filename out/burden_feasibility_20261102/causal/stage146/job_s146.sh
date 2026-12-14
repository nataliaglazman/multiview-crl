#!/bin/bash
# Stage 146 inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 7 Dec about 12:49, before any result): does
# seed 42's 20-unit code add to both autoencoders for prognosis, tau PET and CSF, finer cognition, or person traits?
# more_labels.py beside this script, with its pinned modules; the user's tables in adni/stage146/tables/ (they stay
# there). Only score.json (aggregates) is meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage146/job_s146.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage146
export PYTHONPATH=$D/stage146:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 146 on $(hostname)"
python -c "import more_labels as M, adni_anchors, added_value, code_to_code, name_content, adni_confounding, biomarker_graph
for m in (M, adni_anchors, added_value, code_to_code, name_content, adni_confounding, biomarker_graph):
    assert m.__file__.endswith('/stage146/' + m.__name__ + '.py'), m.__file__
print('more_labels.py and its pinned modules, from stage146')"
python "$D/stage146/more_labels.py" score "$O/score.json" --exports "$A/stage131/exports" \
    --ae64 "$A/stage120/trained.npz" --ae16 "$A/stage115b_autoencoder/trained.npz" --scans "$A/stage105/anchors.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" --demographics "$A/stage112b/demographics.csv" \
    --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" \
    --tables "$O/tables" > "$O/logs/score.log" 2>&1
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/score.json"; then echo "score.json holds a subject ID"; exit 1; fi
echo "$(date '+%F %T') stage 146 DONE"
