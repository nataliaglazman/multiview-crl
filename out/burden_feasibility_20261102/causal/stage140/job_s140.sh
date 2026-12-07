#!/bin/bash
# Stage 140 inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 7 Dec about 08:30, before any result):
# stage 139's own parts (the table's at every k and stage 112's of the five anchors) read from stage 131's six exports
# (2 mm and 3 mm, seeds 42, 1 and 2) and both banks' images, by resolution_own.py beside this script with stage 139's
# own_parts.py and the modules it pins. Also the replicas of stage 131's seven anchors and stage 112b's own shares;
# stage 139's replica runs on the PC. Only score.json (aggregates) is meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage140/job_s140.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage140
export PYTHONPATH=$D/stage140:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 140 on $(hostname)"
python -c "import adni_anchors as A, shared_measures as S, adni_confounding as C, own_parts as O, resolution_own as R
for m in (A, S, C, O, R):
    assert m.__file__.endswith('/stage140/' + m.__name__ + '.py'), m.__file__
print('the pinned adni_anchors.py, shared_measures.py, adni_confounding.py and own_parts.py, and resolution_own.py, from stage140')"
python "$D/stage140/resolution_own.py" score "$O/score.json" --anchors "$A/stage105/anchors.csv" \
    --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" \
    --tables "$A/stage112b/demographics.csv" "$A/stage112b/apoe.csv" --exports "$A/stage131/exports" \
    --bank3 "$A/bank_n4_64" --bank2 "$A/bank_n4_96" --stage131 "$A/stage131/score.json" \
    --stage122 "$A/stage122/score.json" > "$O/logs/score.log" 2>&1
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/score.json"; then echo "score.json holds a subject ID"; exit 1; fi
echo "$(date '+%F %T') stage 140 DONE"
