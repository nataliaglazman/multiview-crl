#!/bin/bash
# Stage 493, part 2 (RULES2.md): the scoring of the finished 1 mm copy or copies; processor only, no training. Runs inside a cluster job that is already up (inside493b.sh), at most 16 processors.
#   bash score493b.sh 42          or   bash score493b.sh 42 1 2
# Files with one row a person stay in adni/stage493/net/score/s*/local on the cluster. Always exits 0; the last line says how it ended. Pieces that are done are kept.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage493 O=$D/adni/stage493/net/score SEEDS="$*"
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case "$SEEDS" in 42|"42 1 2") ;; *) stop "copies: 42, or 42 1 2" ;; esac
for f in stage493/frozen.sha256 stage493/frozen2.sha256 stage493/frozen3.sha256 stage487/frozen.sha256 stage486/frozen.sha256 stage481/frozen.sha256 stage476/frozen.sha256 stage418u/frozen_u.sha256; do (cd "$D/${f%/*}" && sha256sum -c --quiet "${f##*/}") || stop "a program of ${f%/*} changed"; done
for pair in stage420/read420.py:fe8cf463afd5 stage409b/layers409.py:bcf613529532 stage406/read406.py:6a46f8b67c24 stage400/read400.py:3bec8d4ddf11 stage384/read384.py:1a04d9eb9c43 stage260/score260.py:1b4d75bfdf3e \
    stage187/code_to_code.py:161ddf192cb7 stage304/quick/bias304.py:cc98d4b877ca stage90/panel_check.py:92e7c6423f08 adni/stage481/asked_B.npz:61a9b4c11a34; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
for s in $SEEDS; do [ -s $A/stage493/net/DONE_s$s ] || stop "copy $s is not trained"; done
mkdir -p $O/logs
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
export PYTHONPATH=$H:$D/stage487:$D/stage486:$D/stage481:$D/stage476:$D/stage418u:$D/stage420:$D/stage415:$D/stage409b:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage410:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
echo "$(date '+%F %T') START stage 493, part 2, scoring of $SEEDS on $(hostname); rules $(sha256sum $H/RULES2.md | cut -c1-12)"
piece() { # THREADS PROGRAM WHAT FOLDER ARGS...
    local name=${2}_$3_$(basename "$4")
    [ -e "$O/logs/$name.done" ] && return 0
    OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 python $H/$2.py $3 $4 --adni $A "${@:5}" > "$O/logs/$name.log" 2>&1 || { echo "$name FAILED: $(tail -n 1 "$O/logs/$name.log" | cut -c1-300)"; return 1; }
    touch "$O/logs/$name.done"; echo "$(date '+%F %T') $name: $(tail -n 1 "$O/logs/$name.log" | cut -c1-200)"
}
for s in $SEEDS; do piece 4 net493 codes $O/s$s --seed $s || stop "a piece failed"; done
for s in $SEEDS; do
    piece 1 net493 trips $O/s$s --jobs 5 & one=$!
    piece 1 recount493b count $O/s$s --seed $s --jobs 8 & two=$!
    { piece 1 net493 count $O/s$s --jobs 3 && piece 1 net493 protocol $O/s$s --jobs 3; } & three=$!
    bad=0; for p in $one $two $three; do wait $p || bad=1; done; [ $bad = 0 ] || stop "a piece failed"
done
rm -f $O/logs/*_answer_score.done $O/logs/*_compare_score.done
piece 1 net493 answer $O --seeds $SEEDS && piece 1 recount493b compare $O --seeds $SEEDS || stop "a piece failed"
n=$(cat $O/*.txt $O/*.json $O/s*/*.json $O/logs/*.log 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true); [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
echo "$(date '+%F %T') $(tail -n 1 "$O/recount.txt" | cut -c1-60)"
echo "$(date '+%F %T') JOB DONE"
