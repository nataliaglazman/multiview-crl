#!/bin/bash
# Stage 174 inside one Run:ai CPU job (rules in causal/stage174/NOTES.md, written 10 Dec about 17:05, before any
# result): diagnosis.py score on the codes, autoencoders, image scores and tables where they are on the cluster. Only
# score.json (aggregates) and the log are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage174/job_s174.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage174
export PYTHONPATH=$D/stage174:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 174 on $(hostname)"
python -c "import diagnosis, adni_anchors, added_value, code_to_code, biomarker_graph, leftover_tests, more_labels
for m in (diagnosis, adni_anchors, added_value, code_to_code, biomarker_graph, leftover_tests, more_labels):
    assert m.__file__.endswith('/stage174/' + m.__name__ + '.py'), m.__file__
print('diagnosis.py and its pinned modules, from stage174')"
python "$D/stage174/diagnosis.py" score "$O/score.json" --exports "$A/stage131/exports" --exports1 "$A/stage157/exports" \
    --ae-dir157 "$A/stage157" --ae64 "$A/stage120/trained.npz" --ae64s1 "$A/stage148/ae64_s1/trained.npz" \
    --ae64s2 "$A/stage148/ae64_s2/trained.npz" --bank3 "$A/bank_n4_64" --bank2 "$A/bank_n4_96" \
    --anchors "$A/stage105/anchors.csv" --manifest "$A/bank_n4_64/manifest.csv" \
    --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" \
    --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" --tables "$A/stage146/tables" \
    > "$O/logs/score.log" 2>&1
grep -E "^(cn_|mci_|conversion|SCORE)" "$O/logs/score.log" | cut -c1-200 || true
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/score.json"; then echo "score.json holds a subject ID"; exit 1; fi
echo "$(date '+%F %T') stage 174 DONE"
