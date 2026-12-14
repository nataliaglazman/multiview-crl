#!/bin/bash
# Stage 173 inside one Run:ai CPU job (rules in causal/stage173/NOTES.md, written 10 Dec about 12:50, before any
# result): new_labels.py score on the user's new tables (adni/stage173/tables), the codes, the autoencoders and the
# banks where they are on the cluster. Only score.json (aggregates) and the log are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage173/job_s173.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage173
export PYTHONPATH=$D/stage173:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 173 on $(hostname)"
python -c "import new_labels, adni_anchors, added_value, code_to_code, name_content, own_parts, shared_measures
import adni_confounding, biomarker_graph, adni_audit, nuisance, both_views, swap_tests, leftover_tests, more_labels
for m in (new_labels, adni_anchors, added_value, code_to_code, name_content, own_parts, shared_measures,
          adni_confounding, biomarker_graph, adni_audit, nuisance, both_views, swap_tests, leftover_tests, more_labels):
    assert m.__file__.endswith('/stage173/' + m.__name__ + '.py'), m.__file__
print('new_labels.py and its pinned modules, from stage173')"
python "$D/stage173/new_labels.py" score "$O/score.json" --tables "$O/tables" --exports "$A/stage131/exports" \
    --exports1 "$A/stage157/exports" --ae-dir157 "$A/stage157" --ae64 "$A/stage120/trained.npz" \
    --ae64s1 "$A/stage148/ae64_s1/trained.npz" --ae64s2 "$A/stage148/ae64_s2/trained.npz" \
    --ae16 "$A/stage115b_autoencoder/trained.npz" --bank3 "$A/bank_n4_64" --bank2 "$A/bank_n4_96" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" \
    --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" \
    --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" > "$O/logs/score.log" 2>&1
grep -E "^counts|^direct|^SCORE" "$O/logs/score.log" | cut -c1-300 || true
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/score.json"; then echo "score.json holds a subject ID"; exit 1; fi
echo "$(date '+%F %T') stage 173 DONE"
