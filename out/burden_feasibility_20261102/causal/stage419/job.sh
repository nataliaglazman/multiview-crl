#!/bin/bash
# From the cluster checkout. One CPU job, no network training.
set -euo pipefail
D=out/burden_feasibility_20261102
A=$D/adni H=$D/stage419 O=$D/adni/stage419
mkdir -p "$O"
exec >> "$O/job.log" 2>&1
trap 'echo "Scoring failed on line $LINENO"; exit 0' ERR
echo "$(date -u) starting stage 419"
(cd "$H" && sha256sum --quiet -c frozen.sha256)
for pair in stage305/score305.py:2eef42049537 stage317/plain317.py:86b931499eba stage281/core281.py:f670bf5e227f \
    stage260/score260.py:1b4d75bfdf3e stage187/own_parts.py:11daf0021267 stage187/adni_anchors.py:da8b2c4ebbc8 \
    stage187/shared_measures.py:bc51d9a6b49d stage304/quick/both304.py:584935bd9093 stage90/panel_check.py:92e7c6423f08 \
    stage187/width.py:ffd8cc89842d stage187/code_to_code.py:161ddf192cb7 stage281/score281.py:89e58ef37959 \
    adni/bank_n4_64/manifest.csv:23f7a76184c5 adni/stage105/anchors.csv:9b483b2b54c1 adni/stage138/freesurfer.csv:c121d1fd11f4; do
    test "$(sha256sum "$D/${pair%%:*}" | cut -c1-12)" = "${pair##*:}"
done
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export PYTHONPATH=$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.
python "$H/score419.py" "$A"
if grep -qaE '[0-9]{3}_S_[0-9]{3,5}' "$O/result.json"; then echo "Report rejected"; exit 0; fi
sha256sum "$O/result.json"
echo "$(date -u) DONE"
