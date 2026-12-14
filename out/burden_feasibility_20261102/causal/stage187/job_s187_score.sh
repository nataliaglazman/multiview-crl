#!/bin/bash
# Stage 187's scoring inside one Run:ai CPU job (rules in causal/stage187/NOTES.md: written 11 Dec about 13:15, A1 13:20,
# A2 12 Dec 09:27, before any of its results): retrain.py score, stage 185's pipeline with the retrained codes, stage
# 186's groups, stage 188's memorisation measure and the run logs' evaluations. Only score.json (aggregates) and the logs
# are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage187/job_s187_score.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage187
export PYTHONPATH=$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
export PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 187 scoring on $(hostname)"
python -c "import retrain, edge, memorisation, recross, verify, width, diagnosis, new_labels, adni_anchors, added_value
import code_to_code, name_content, own_parts, shared_measures, adni_confounding, biomarker_graph, adni_audit, nuisance
import both_views, swap_tests, leftover_tests, more_labels
for m in (retrain, edge, memorisation, recross, verify, width, diagnosis, new_labels, adni_anchors, added_value,
          code_to_code, name_content, own_parts, shared_measures, adni_confounding, biomarker_graph, adni_audit, nuisance,
          both_views, swap_tests, leftover_tests, more_labels):
    assert m.__file__.endswith('/stage187/' + m.__name__ + '.py'), m.__file__
print('retrain.py and its pinned modules, from stage187')"
python "$D/stage187/retrain.py" score "$O/score.json" --exports187 "$A/stage187" --logs "$A/logs" \
    --exposure "$D/stage186/exposure.json" --labels "$D/stage186/labels_2mm.npz" \
    --exports20 "$A/stage131/exports" --exports150 "$A/stage150" --ae-dir157 "$A/stage157" --ae-wide "$A/stage175" \
    --bank2 "$A/bank_n4_96" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score.log" 2>&1
grep -E "^(codes|whole|own|SCORE)" "$O/logs/score.log" | cut -c1-200 || true
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/score.json"; then echo "score.json holds a subject ID"; exit 1; fi
echo "$(date '+%F %T') stage 187 scoring DONE"
