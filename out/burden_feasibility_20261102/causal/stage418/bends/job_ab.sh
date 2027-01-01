#!/bin/bash
# Part AB (RULES_AB.md). usage: job_ab.sh SIZE SEED. Processor job, group averages only. Always exits 0.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage418bends O=$A/stage418ab
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
(cd $H && sha256sum -c --quiet frozen_ab.sha256) || stop "a frozen file changed"
(cd $D && sha256sum -c --quiet stage418bends/older_ab.sha256) || stop "an older stage's program changed"
mkdir -p $O/logs
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=16
export PYTHONPATH=$H:$D/stage432:$D/stage430:$D/stage418u:$D/stage420:$D/stage415:$D/stage409b:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage410:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
echo "$(date '+%F %T') START part AB, $1 mm, seed $2, on $(hostname)"
python $H/ab_bends.py part $O --adni $A --size $1 --seed $2 --jobs 16 > $O/logs/ab_$1_$2.log 2>&1 || stop "$(tail -n 1 $O/logs/ab_$1_$2.log | cut -c1-300)"
echo "$(date '+%F %T') $(tail -n 1 $O/logs/ab_$1_$2.log | cut -c1-200)"
if [ "$(grep -l 'PART DONE' $O/logs/ab_?_*.log | wc -l)" = 9 ]; then
    python $H/ab_bends.py result $O --adni $A > $O/logs/result.log 2>&1 || stop "$(tail -n 1 $O/logs/result.log | cut -c1-300)"
fi
n=$(cat $O/best_step.txt $O/logs/*.log 2>/dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true); [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
echo "$(date '+%F %T') JOB DONE"
