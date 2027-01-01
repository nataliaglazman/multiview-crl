#!/bin/bash
set -euo pipefail
D=out/burden_feasibility_20261102
A=$D/adni H=$D/stage435 O=$D/adni/stage435
trap 'echo "SCORING FAILED line $LINENO" >&2' ERR
(cd "$H" && sha256sum -c --quiet prep.sha256 && sha256sum -c --quiet train.sha256 && sha256sum -c --quiet score.sha256)
(cd "$D/stage418three" && sha256sum -c --quiet frozen_three.sha256)
(cd "$D/stage418u" && sha256sum -c --quiet frozen_u.sha256)
for j in M42 R42 M1 R1 M2 R2; do test -s "$O/DONE_$j"; done
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$H:$D/stage418three:$D/stage418u:$D/stage420:$D/stage415:$D/stage409b:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage410:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
date -u
python "$H/score435.py" "$A"
if grep -aqE '[0-9]{3}_S_[0-9]{3,5}' "$O/summary.json"; then echo "identifier check failed"; exit 1; fi
(cd "$O" && sha256sum summary.json > summary.tmp.sha256 && mv summary.tmp.sha256 summary.sha256)
echo "JOB DONE score"
