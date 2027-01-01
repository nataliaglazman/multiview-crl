#!/bin/bash
# Stage 496 (RULES.md): one processor job on saved features and codes. Small heads are trained, no network.   bash out/burden_feasibility_20261102/stage496/job496.sh
# Files with one row a person stay in adni/stage496/local on the cluster. Always exits 0; the last line says how it ended. A pod that is started again keeps what is done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage496 O=$D/adni/stage496 J=${S496_JOBS:-16}
mkdir -p "$O/logs"
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
(cd "$H" && sha256sum -c --quiet frozen.sha256) || stop "a frozen file changed"
while read -r want file; do [ "$(sha256sum "$D/$file" 2> /dev/null | cut -c1-12)" = "$want" ] || stop "$file is not the checked $want"; done < "$H/needs.txt"
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
export PYTHONPATH=$H:$D/stage481:$D/stage476:$D/stage418u:$D/stage420:$D/stage415:$D/stage409b:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage410:$D/stage433:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
echo "$(date '+%F %T') START stage 496 on $(hostname); rules $(sha256sum "$H/RULES.md" | cut -c1-12)"
piece() { # THREADS PROGRAM WHAT ARGS...: once; its log in logs/
    local name=${2}_$3
    [ -e "$O/logs/$name.done" ] && return 0
    OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 python "$H/$2.py" "$3" "$O" --adni "$A" "${@:4}" > "$O/logs/$name.log" 2>&1 || { echo "$2 $3 FAILED: $(tail -n 1 "$O/logs/$name.log" | cut -c1-300)"; return 1; }
    touch "$O/logs/$name.done"; echo "$(date '+%F %T') $2 $3: $(tail -n 1 "$O/logs/$name.log" | cut -c1-260)"
}
half=$(((J + 1) / 2))
piece 2 heads496 make --jobs "$half" ${S496_STEPS:+--steps $S496_STEPS} || stop "a piece failed"
piece 1 score496 look --jobs "$J" && piece 1 score496 words || stop "a piece failed"
piece 1 recount496 codes --jobs "$J" || stop "a piece failed"
piece 1 recount496 count --jobs "$half" & one=$!
piece 1 recount496 graphs --jobs "$half" & two=$!
bad=0; for p in $one $two; do wait $p || bad=1; done; [ $bad = 0 ] || stop "a piece failed"
piece 1 recount496 compare && piece 1 score496 show || stop "a piece failed"
n=$(cat "$O"/*.txt "$O"/*.json "$O"/logs/*.log 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true); [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
echo "$(date '+%F %T') $(head -n 1 "$O/answer.txt" | cut -c1-120)"
echo "$(date '+%F %T') JOB DONE"
