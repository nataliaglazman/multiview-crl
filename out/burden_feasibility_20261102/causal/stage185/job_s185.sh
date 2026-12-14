#!/bin/bash
# Stage 185 inside one Run:ai CPU job (rules in causal/stage185/NOTES.md, written 11 Dec about 12:50, before any of its
# results): suppression.py score, where the wide autoencoder's lead lies and the codes' spectra (stage 181 part B's readout).
# Only score.json (aggregates) and the log are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage185/job_s185.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage185
export PYTHONPATH=$D/stage185:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
export PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 185 on $(hostname)"
python -c "import suppression, recross, verify, width, diagnosis, new_labels, adni_anchors, added_value, code_to_code, name_content
import own_parts, shared_measures, adni_confounding, biomarker_graph, adni_audit, nuisance, both_views, swap_tests
import leftover_tests, more_labels
for m in (suppression, recross, verify, width, diagnosis, new_labels, adni_anchors, added_value, code_to_code, name_content,
          own_parts, shared_measures, adni_confounding, biomarker_graph, adni_audit, nuisance, both_views, swap_tests,
          leftover_tests, more_labels):
    assert m.__file__.endswith('/stage185/' + m.__name__ + '.py'), m.__file__
print('suppression.py and its pinned modules, from stage185')"
python "$D/stage185/suppression.py" score "$O/score.json" \
    --exports20 "$A/stage131/exports" --exports150 "$A/stage150" --ae-dir157 "$A/stage157" --ae-wide "$A/stage175" \
    --bank2 "$A/bank_n4_96" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score.log" 2>&1
grep -E "^(spectra|whole|own|SCORE)" "$O/logs/score.log" | cut -c1-200 || true
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/score.json"; then echo "score.json holds a subject ID"; exit 1; fi
echo "$(date '+%F %T') stage 185 DONE"
