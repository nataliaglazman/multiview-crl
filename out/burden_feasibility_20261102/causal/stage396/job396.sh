#!/bin/bash
# Stage 396 executes in one CPU pod. Only validated, aggregate arrays are returned.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
H=$D/stage396
A=$D/adni
O=$A/stage396
mkdir -p "$O"
echo "START stage 396"
(cd "$H" && sha256sum --quiet -c inputs.sha256)
while read -r path digest; do
    actual=$(sha256sum "$D/$path" | cut -c1-12)
    test "$actual" = "$digest" || { echo "CHECK FAILED $path"; exit 1; }
done < "$H/references.txt"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl396
export PYTHONPATH=$H:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
python "$H/score396.py" "$A" --jobs 16
echo "DONE stage 396"
