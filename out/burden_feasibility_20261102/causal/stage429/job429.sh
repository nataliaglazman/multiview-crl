#!/bin/bash
# Stage 429 (RULES.md, SETUP.md). Processor job, saved codes, group numbers only. Gates first; nothing is read if one fails. Always exits 0; a new pod goes on from what is done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage429 O=$A/stage429
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
(cd $H && sha256sum -c --quiet frozen_429.sha256) || stop "a frozen file changed"
[ "$(sha256sum $D/stage377/extra377.py | cut -c1-12)" = a915734eced3 ] && [ "$(sha256sum $D/stage418s189/bend418.py | cut -c1-12)" = 0edca8717e47 ] || stop "an older program changed"
(cd $D/stage418u && sha256sum -c --quiet frozen_u.sha256) || stop "stage 418u's programs changed"
mkdir -p $O/logs
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
export PYTHONPATH=$H:$D/stage418u:$D/stage420:$D/stage415:$D/stage409b:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage410:$D/stage377:$D/stage418s189:$D/stage294:$D/stage291:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor:$D/stage222
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$(date '+%F %T') START stage 429 on $(hostname); rules $(sha256sum $H/RULES.md | cut -c1-12)"
run() {  # NAME LASTWORDS ARGS...
    local name=$1 want=$2; shift 2
    grep -q "^$want" $O/logs/$name.log 2> /dev/null && return 0
    python $H/extra429.py "$@" > $O/logs/$name.log 2>&1
    grep -q "^$want" $O/logs/$name.log || stop "$name: $(tail -n 1 $O/logs/$name.log | cut -c1-300)"
    echo "$(date '+%F %T') $name: $(tail -n 1 $O/logs/$name.log | cut -c1-200)"
}
run madeup "MADEUP PASSES" madeup $O/madeup.txt --jobs 16
run gate "GATE PASSES" gate $O --adni $A --jobs 16
run read "READ DONE" read $O --jobs 16 --adni $A --anchors $A/stage105/anchors.csv --freesurfer $A/stage138/freesurfer.csv --manifest $A/bank_n4_64/manifest.csv --demographics $A/stage112b/demographics.csv --apoe $A/stage112b/apoe.csv --plasma $A/stage115/upenn_plasma.csv --mmse $A/stage115/mmse.csv --tables146 $A/stage146/tables --tables173 $A/stage173/tables --ashs $A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv
run result "RESULT DONE" result $O
n=$(cat $O/*.txt $O/*.json $O/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true); [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
echo "$(date '+%F %T') JOB DONE"
