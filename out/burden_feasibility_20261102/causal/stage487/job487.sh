#!/bin/bash
# Stage 487 (rules: RULES.md) inside one Run:ai V100: one more copy of the new network, then its scoring with the same job's processors.   bash out/burden_feasibility_20261102/stage487/job487.sh 1 | 2
# The job that is scored second also puts all three copies together. Files with one row a person stay in adni/stage487/s*/local on the cluster.
# Always exits 0 (Run:ai would start the pod again); the last line says how it ended. A pod that starts again keeps what is done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage487 O=$D/adni/stage487 SEED=${1:?1 or 2}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case "$SEED" in 1 | 2) ;; *) stop "unsupported seed $SEED" ;; esac
for f in stage487/frozen.sha256 stage486/frozen.sha256 stage481/frozen.sha256 stage476/frozen.sha256 stage418u/frozen_u.sha256; do (cd "$D/${f%/*}" && sha256sum -c --quiet "${f##*/}") || stop "a program of ${f%/*} changed"; done
for pair in stage420/read420.py:fe8cf463afd5 stage409b/layers409.py:bcf613529532 stage406/read406.py:6a46f8b67c24 stage400/read400.py:3bec8d4ddf11 stage384/read384.py:1a04d9eb9c43 stage260/score260.py:1b4d75bfdf3e \
    stage187/code_to_code.py:161ddf192cb7 stage304/quick/bias304.py:cc98d4b877ca stage90/panel_check.py:92e7c6423f08 adni/stage481/asked_B.npz:61a9b4c11a34; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
echo "$(date '+%F %T') START stage 487, seed $SEED on $(hostname); rules $(sha256sum $H/RULES.md | cut -c1-12)"
bash $H/train487.sh "$SEED" || stop "the training"

export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$H:$D/stage486:$D/stage481:$D/stage476:$D/stage418u:$D/stage420:$D/stage415:$D/stage409b:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage410:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
piece() { # FOLDER PROGRAM WHAT ARGS...
    local name=${2}_$3; mkdir -p "$1/logs"
    [ -e "$1/logs/$name.done" ] && return 0
    python $H/$2.py $3 $1 --adni $A "${@:4}" > "$1/logs/$name.log" 2>&1 || { echo "$2 $3 FAILED: $(tail -n 1 "$1/logs/$name.log" | cut -c1-300)"; return 1; }
    touch "$1/logs/$name.done"; echo "$(date '+%F %T') $2 $3: $(tail -n 1 "$1/logs/$name.log" | cut -c1-200)"
}
clean() { local n; n=$(cat "$1"/*.txt "$1"/*.json "$1"/logs/*.log 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true); [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"; }
P=$O/s$SEED
piece $P score487 codes --seed $SEED || stop "a piece failed"
piece $P score487 trips --jobs 8 & one=$!
piece $P recount487 count --seed $SEED --jobs 6 & two=$!
{ piece $P score487 count --jobs 2 && piece $P score487 protocol --jobs 2; } & three=$!
bad=0; for p in $one $two $three; do wait $p || bad=1; done; [ $bad = 0 ] || stop "a piece failed"
clean $P
touch $O/SCORED_$SEED
if [ -e $O/SCORED_1 ] && [ -e $O/SCORED_2 ]; then
    mkdir $O/together 2> /dev/null && echo $SEED > $O/together/by
    if [ "$(cat $O/together/by 2> /dev/null)" = "$SEED" ]; then
        piece $O score487 answer && piece $O recount487 compare || stop "a piece failed"
        clean $O
        echo "$(date '+%F %T') $(tail -n 1 "$O/recount.txt" | cut -c1-60)"
    else echo "$(date '+%F %T') the other job puts the copies together"; fi
else echo "$(date '+%F %T') the other copy is not scored yet; its job puts the copies together"; fi
echo "$(date '+%F %T') JOB DONE"
