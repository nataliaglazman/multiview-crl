#!/bin/bash
# Stage 418, three copies each (RULES.md). Processor job, group numbers only. Always exits 0.   job_three.sh first|second
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage418three O=$A/stage418three
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
(cd $H && sha256sum -c --quiet frozen_three.sha256) || stop "a frozen file changed"
[ "$(sha256sum $D/stage420/warm.py | cut -c1-12)" = 554f7c5bbcae ] && [ "$(sha256sum $D/stage420/style420.py | cut -c1-12)" = d836fdfe36e7 ] && [ "$(sha256sum $D/stage420/read420.py | cut -c1-12)" = fe8cf463afd5 ] || stop "stage 420's programs changed"
(cd $D/stage418u && sha256sum -c --quiet frozen_u.sha256) || stop "stage 418u's programs changed"
mkdir -p $O/logs
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
export PYTHONPATH=$H:$D/stage418u:$D/stage420:$D/stage415:$D/stage409b:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage410:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
echo "$(date '+%F %T') START three against three, ${1:-first} on $(hostname); rules $(sha256sum $H/RULES.md | cut -c1-12)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python $H/three418.py $O --adni $A --jobs 14 > $O/logs/run_${1:-first}.log 2>&1 || stop "$(tail -n 1 $O/logs/run_${1:-first}.log | cut -c1-300)"
n=$(cat $O/*.txt $O/result.json $O/logs/*.log 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true); [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
echo "$(date '+%F %T') JOB DONE ${1:-first}: $(tail -n 1 $O/logs/run_${1:-first}.log | cut -c1-200)"
