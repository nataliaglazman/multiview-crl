#!/bin/bash
# Own parts from saved codes (RULES.md). Processor job, no training, group numbers only. Always exits 0.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage418own O=$A/stage418own
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
(cd $H && sha256sum -c --quiet frozen_own.sha256) || stop "a frozen file changed"
(cd $D/stage418u && sha256sum -c --quiet frozen_u.sha256) || stop "stage 418u's programs changed"
for x in stage384/read384.py:1a04d9eb9c43 stage409b/layers409.py:bcf613529532 stage260/score260.py:1b4d75bfdf3e stage304/quick/bias304.py:cc98d4b877ca stage187/code_to_code.py:161ddf192cb7 stage187/adni_audit.py:c9dd99300fd3; do
    [ "$(sha256sum "$D/${x%%:*}" | cut -c1-12)" = "${x##*:}" ] || stop "${x%%:*} changed"
done
mkdir -p $O/logs
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
export PYTHONPATH=$H:$D/stage418u:$D/stage420:$D/stage415:$D/stage409b:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage410:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
echo "$(date '+%F %T') START own parts on $(hostname); rules $(sha256sum $H/RULES.md | cut -c1-12)"
step() { # THREADS COMMAND ARGS...
    OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 python $H/own418.py "$2" $O --adni $A "${@:3}" > "$O/logs/$2.log" 2>&1 || { echo "$2 FAILED: $(tail -n 1 "$O/logs/$2.log" | cut -c1-400)"; return 1; }
    echo "$(date '+%F %T') $2: $(tail -n 1 "$O/logs/$2.log" | cut -c1-300)"
}
rm -f $O/result.txt
step 1 gate --jobs "${JOBS:-15}" && step 1 read --jobs "${JOBS:-15}" && step 1 result
n=$(cat $O/*.txt $O/*.json $O/logs/*.log 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true); [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
[ -s $O/result.txt ] && echo "$(date '+%F %T') JOB DONE" || stop "no result"
