#!/bin/bash
set -euo pipefail
D=out/burden_feasibility_20261102
H=$D/stage435
O=$D/adni/stage435
export PYTHONPATH=$D/stage418p:$D/stage305:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
(cd "$H" && sha256sum --quiet -c prep.sha256)
(cd "$D/stage418p" && sha256sum --quiet -c frozen_p.sha256)
date -u
if ! (cd "$O" && test -f scores.sha256 && sha256sum --quiet -c scores.sha256); then
    python "$H/patterns435.py" "$D/adni/bank_n4_96" "$O/scores.npz"
    (cd "$O" && sha256sum scores.npz > scores.tmp && mv scores.tmp scores.sha256)
fi
echo "PATTERNS DONE"
