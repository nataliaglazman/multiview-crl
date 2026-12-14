#!/bin/bash
# Stage 181 inside one Run:ai CPU job (rules in causal/stage181/NOTES.md, written 11 Dec about 08:56, before any of its
# results): recross.py score, stage 154's V, stage 157's both-scan gap and stage 175's width comparison re-read with K',
# cross-fitted over all subjects. Only score.json (aggregates) and the log are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage181/job_s181.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage181
export PYTHONPATH=$D/stage181:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
export PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 181 on $(hostname)"
python -c "import recross, verify, width, diagnosis, new_labels, adni_anchors, added_value, code_to_code, name_content
import own_parts, shared_measures, adni_confounding, biomarker_graph, adni_audit, nuisance, both_views, swap_tests
import leftover_tests, more_labels
for m in (recross, verify, width, diagnosis, new_labels, adni_anchors, added_value, code_to_code, name_content,
          own_parts, shared_measures, adni_confounding, biomarker_graph, adni_audit, nuisance, both_views, swap_tests,
          leftover_tests, more_labels):
    assert m.__file__.endswith('/stage181/' + m.__name__ + '.py'), m.__file__
print('recross.py and its pinned modules, from stage181')"
python "$D/stage181/recross.py" score "$O/score.json" \
    --exports "$A/stage131/exports" --exports1 "$A/stage157/exports" --ae-dir157 "$A/stage157" \
    --ae64 "$A/stage120/trained.npz" --ae64s1 "$A/stage148/ae64_s1/trained.npz" \
    --ae64s2 "$A/stage148/ae64_s2/trained.npz" --ae16 "$A/stage115b_autoencoder/trained.npz" --bank3 "$A/bank_n4_64" \
    --bank2 "$A/bank_n4_96" --exports20 "$A/stage131/exports" --exports150 "$A/stage150" --ae-wide "$A/stage175" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score.log" 2>&1
grep -E "^(A |B |SCORE)" "$O/logs/score.log" | cut -c1-200 || true
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/score.json"; then echo "score.json holds a subject ID"; exit 1; fi
echo "$(date '+%F %T') stage 181 DONE"
