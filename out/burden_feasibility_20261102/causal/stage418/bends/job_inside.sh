#!/bin/bash
# Stage 418, readings of networks that exist (RULES_S.md). Processor job, group numbers only. Always exits 0.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage418bends O=$A/stage418five
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
(cd $H && sha256sum -c --quiet frozen_inside.sha256) || stop "a frozen file changed"
[ "$(sha256sum $D/stage420/read420.py | cut -c1-12)" = fe8cf463afd5 ] || stop "stage 420's program changed"
(cd $D/stage418u && sha256sum -c --quiet frozen_u.sha256) || stop "stage 418u's programs changed"
mkdir -p $O/logs
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
export PYTHONPATH=$H:$D/stage418u:$D/stage420:$D/stage415:$D/stage409b:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage410:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
echo "$(date '+%F %T') START inside (part S) on $(hostname); rules $(sha256sum $H/RULES_S.md | cut -c1-12)"
step() { # THREADS COMMAND
    OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 python $H/inside_bends.py $2 $O --adni $A --jobs 16 > $O/logs/S_$2.log 2>&1 || stop "$2: $(tail -n 1 $O/logs/S_$2.log | cut -c1-300)"
    echo "$(date '+%F %T') $2: $(tail -n 1 $O/logs/S_$2.log | cut -c1-200)"
}
[ -s $O/S_checks.json ] || step 16 layer
step 1 read; step 2 result
n=$(cat $O/S_* $O/logs/S_*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true); [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
echo "$(date '+%F %T') JOB DONE"
