#!/bin/bash
# Stage 164 inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 8 Dec about 18:40, amended at build
# before any ADNI result). Reads stage 159's inputs where they are on the cluster (stage 156's cached rows, read only;
# stage 131's exports, stage 157's 2 mm 20-unit autoencoders, stage 156's floors, stage 144's AE96, the ADNI tables)
# and the 2 mm bank's arrays and manifest (the scan statistics, centroids and mask columns). Only score.json
# (aggregates over subjects) is meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage164/job_s164.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage164
export PYTHONPATH=$D/stage164:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 164 on $(hostname)"
python -c "import nfl_check as C, beyond_fs, leftover_tests, region_adni, adni_anchors, name_content, nuisance
for m in (C, beyond_fs, leftover_tests, region_adni, adni_anchors, name_content, nuisance):
    assert m.__file__.endswith('/stage164/' + m.__name__ + '.py'), m.__file__
print('nfl_check.py and its pinned modules, from stage164')"
for s in 42 1 2; do
    [ -s "$A/stage157/ae96_u20_s$s/training.json" ] || { echo "missing: stage 157's ae96_u20_s$s"; exit 1; }
done
echo "$(date '+%F %T') the score"
python "$D/stage164/nfl_check.py" score "$O/score.json" "$A/stage156/work" --exports "$A/stage131/exports" \
    --ae20 "$A/stage157" --ae96 "$A/stage144/ae96/trained.npz" --floors "$A/stage156/floors" \
    --bank "$A/bank_n4_96" --manifest "$A/bank_n4_96/manifest.csv" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" \
    --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" --tables "$A/stage146/tables" \
    --jobs 16 > "$O/logs/score.log" 2>&1
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/score.json"; then echo "score.json holds a subject ID"; exit 1; fi
echo "$(date '+%F %T') stage 164 DONE"
