#!/bin/bash
# Stage 418: the count with site averages out (RULES_Y.md). Processor job, group numbers only.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni H=$D/stage418s3
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$H:$D/stage409b:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage410:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
echo "$(date '+%F %T') START count, site out, on $(hostname)"
export H2=$D/stage418county; PYTHONPATH=$H2:$PYTHONPATH python $H2/county418.py $A/stage418county --adni $A --jobs 12 2>&1 | grep -v Warning | cut -c1-300
PYTHONPATH=$H2:$PYTHONPATH python $H2/one_bias418.py $A/stage418county --adni $A 2>&1 | grep -v Warning | cut -c1-300
if [ -s $A/stage418county/result.txt ] && [ -s $A/stage418county/one_bias.txt ]; then echo "$(date "+%F %T") JOB DONE"; else echo "$(date "+%F %T") JOB FAILED"; fi
