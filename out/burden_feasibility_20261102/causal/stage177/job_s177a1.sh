#!/bin/bash
# Stage 177, amendment A1 (rules in causal/stage177/NOTES.md: the stage 10 Dec about 19:35, A1 about 20:49, before any rerun),
# verify.py score: V1, V2 and V3 with the ridge-first readout K', check S and V4 (stages 154 and 157 re-read). Only
# score.json (aggregates) and the log are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage177/job_s177a1.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage177/a1
export PYTHONPATH=$D/stage177:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
export PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 177 A1 on $(hostname)"
python -c "import verify, diagnosis, new_labels, adni_anchors, added_value, code_to_code, name_content, own_parts
import shared_measures, adni_confounding, biomarker_graph, adni_audit, nuisance, both_views, swap_tests, leftover_tests
import more_labels
for m in (verify, diagnosis, new_labels, adni_anchors, added_value, code_to_code, name_content, own_parts,
          shared_measures, adni_confounding, biomarker_graph, adni_audit, nuisance, both_views, swap_tests,
          leftover_tests, more_labels):
    assert m.__file__.endswith('/stage177/' + m.__name__ + '.py'), m.__file__
print('verify.py and its pinned modules, from stage177')"
python "$D/stage177/verify.py" score "$O/score.json" --tables173 "$A/stage173/tables" --tables146 "$A/stage146/tables" \
    --exports "$A/stage131/exports" --exports1 "$A/stage157/exports" --ae-dir157 "$A/stage157" \
    --ae64 "$A/stage120/trained.npz" --ae64s1 "$A/stage148/ae64_s1/trained.npz" \
    --ae64s2 "$A/stage148/ae64_s2/trained.npz" --ae16 "$A/stage115b_autoencoder/trained.npz" --bank3 "$A/bank_n4_64" \
    --bank2 "$A/bank_n4_96" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" --demographics "$A/stage112b/demographics.csv" \
    --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" \
    > "$O/logs/score.log" 2>&1
grep -E "^(label check|V1|V2|V4|SCORE)" "$O/logs/score.log" | cut -c1-200 || true
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/score.json"; then echo "score.json holds a subject ID"; exit 1; fi
echo "$(date '+%F %T') stage 177 A1 DONE"
