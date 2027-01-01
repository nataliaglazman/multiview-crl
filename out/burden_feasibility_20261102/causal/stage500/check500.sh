#!/bin/bash
# Stage 500 (RULES.md): processor only, no training. Runs inside a cluster job that is already up (inside500.sh), at most 16 processors.
# Files with one row a person stay in adni/stage500/local on the cluster. Always exits 0; the last line says how it ended. Pieces that are done are kept.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage500 O=$D/adni/stage500 X=${S500_WORK:-/dev/shm/stage500_$$} MAPS=$D/stage330/maps330.npz
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
trap 'rm -rf "$X"' EXIT
for f in stage500/frozen.sha256 stage492/frozen.sha256 stage487/frozen.sha256 stage486/frozen.sha256 stage481/frozen.sha256 stage476/frozen.sha256 stage418u/frozen_u.sha256; do (cd "$D/${f%/*}" && sha256sum -c --quiet "${f##*/}") || stop "a program of ${f%/*} changed"; done
for pair in stage420/read420.py:fe8cf463afd5 stage409b/layers409.py:bcf613529532 stage406/read406.py:6a46f8b67c24 stage400/read400.py:3bec8d4ddf11 stage384/read384.py:1a04d9eb9c43 stage260/score260.py:1b4d75bfdf3e \
    stage187/code_to_code.py:161ddf192cb7 stage304/quick/bias304.py:cc98d4b877ca stage90/panel_check.py:92e7c6423f08 adni/stage481/asked_B.npz:61a9b4c11a34 stage330/maps330.npz:2b634e72aabc; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
mkdir -p $O/logs
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
export PYTHONPATH=$H:$D/stage492:$D/stage487:$D/stage486:$D/stage481:$D/stage476:$D/stage418u:$D/stage420:$D/stage415:$D/stage409b:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage410:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
echo "$(date '+%F %T') START stage 500 on $(hostname); rules $(sha256sum $H/RULES.md | cut -c1-12)"
piece() { # THREADS PROGRAM WHAT ARGS...
    local name=${2}_$3
    [ -e "$O/logs/$name.done" ] && return 0
    OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 python $H/$2.py $3 $O --adni $A "${@:4}" > "$O/logs/$name.log" 2>&1 || { echo "$2 $3 FAILED: $(tail -n 1 "$O/logs/$name.log" | cut -c1-300)"; return 1; }
    touch "$O/logs/$name.done"; echo "$(date '+%F %T') $2 $3: $(tail -n 1 "$O/logs/$name.log" | cut -c1-200)"
}
if [ ! -e $O/logs/lists500_choose.done ]; then
    rm -f $O/logs/lists500_numbers.done   # the raw numbers live in memory only
    piece 1 lists500 numbers --maps $MAPS --work $X --jobs 16 && piece 1 lists500 choose --maps $MAPS --work $X --jobs 16 || stop "a piece failed"
fi
rm -rf "$X"
piece 16 lists500 lists && piece 16 recount500 lists || stop "a piece failed"
piece 1 lists500 pieces --jobs 8 & one=$!
piece 1 recount500 count --jobs 6 & two=$!
{ piece 1 lists500 count --jobs 2 && piece 1 lists500 protocol --jobs 2; } & three=$!
bad=0; for p in $one $two $three; do wait $p || bad=1; done; [ $bad = 0 ] || stop "a piece failed"
piece 1 lists500 answer && piece 1 recount500 compare || stop "a piece failed"
n=$(cat $O/*.txt $O/*.json $O/logs/*.log 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true); [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
echo "$(date '+%F %T') $(tail -n 1 "$O/recount.txt" | cut -c1-60)"
echo "$(date '+%F %T') JOB DONE"
