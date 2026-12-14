#!/bin/bash
# Stage 159 inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 8 Dec about 14:30, amended about 14:45,
# before any result). Reads stage 156's cached per-subject inputs (adni/stage156/work, read only), stage 131's exports,
# stage 157's 2 mm 20-unit autoencoders, stage 156's floors and the ADNI tables already on the cluster. Only score.json
# (aggregates over subjects) is meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage159/job_s159.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage159
export PYTHONPATH=$D/stage159:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 159 on $(hostname)"
python -c "import beyond_fs as B, leftover_tests, region_adni, adni_anchors, name_content, code_to_code
for m in (B, leftover_tests, region_adni, adni_anchors, name_content, code_to_code):
    assert m.__file__.endswith('/stage159/' + m.__name__ + '.py'), m.__file__
print('beyond_fs.py and its pinned modules, from stage159')"
for s in 42 1 2; do
    [ -s "$A/stage157/ae96_u20_s$s/training.json" ] || echo "stage 157's ae96_u20_s$s has not trained: left out"
done
echo "$(date '+%F %T') the score"
python "$D/stage159/beyond_fs.py" score "$O/score.json" "$A/stage156/work" --exports "$A/stage131/exports" \
    --ae20 "$A/stage157" --ae96 "$A/stage144/ae96/trained.npz" --floors "$A/stage156/floors" \
    --stage150 "$A/stage150" --bank "$A/bank_n4_96" --manifest "$A/bank_n4_96/manifest.csv" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" \
    --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" --tables "$A/stage146/tables" \
    --jobs 16 > "$O/logs/score.log" 2>&1
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/score.json"; then echo "score.json holds a subject ID"; exit 1; fi
echo "$(date '+%F %T') stage 159 DONE"
