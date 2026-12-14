#!/bin/bash
# Stage 193's scoring in one CPU-only Run:ai job, once the four export jobs are done (rules in causal/stage193/NOTES.md):
# curve.py score, with stage 187's readout, stage 185's width.py and stage 188's memorisation.py from the checkout's
# stage187/ (submit_s193.sh checks them against the PC's). Only score.json and the logs (aggregates over subjects) are
# meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage193/job_s193_score.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage193
export PYTHONPATH=$D/stage193:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
export PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 193 scoring on $(hostname)"
python -c "import curve, retrain, memorisation, recross, width, adni_anchors, code_to_code, own_parts, shared_measures
assert curve.__file__.endswith('/stage193/curve.py'), curve.__file__
for m in (retrain, memorisation, recross, width, adni_anchors, code_to_code, own_parts, shared_measures):
    assert m.__file__.endswith('/stage187/' + m.__name__ + '.py'), m.__file__
print('curve.py from stage193; the readout and memorisation modules from stage187')"
python "$D/stage193/curve.py" score "$O/score.json" --exports "$O/exports" --exports189 "$A/stage189/exports" \
    --exports20 "$A/stage131/exports" --ae-dir157 "$A/stage157" --logs "$A/logs" --bank2 "$A/bank_n4_96" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score.log" 2>&1
grep -E "^(codes|whole|own|SCORE)" "$O/logs/score.log" | cut -c1-200 || true
for f in "$O/score.json" "$O/logs/score.log"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
echo "$(date '+%F %T') stage 193 scoring DONE"
