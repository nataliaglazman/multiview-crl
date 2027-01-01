#!/bin/bash
# Stage 503 (rules: RULES.md) inside one Run:ai V100: the one network, then its scoring in the same job.   bash out/burden_feasibility_20261102/stage503/job503.sh
# Files with one row a person stay in adni/stage503 on the cluster. Always exits 0 (Run:ai would start the pod again); the last line says how it ended. A pod that starts again keeps what is done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage503 O=$D/adni/stage503
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
for f in stage503/frozen.sha256 stage418p9/frozen_p9.sha256 stage481/frozen.sha256 stage476/frozen.sha256 stage418u/frozen_u.sha256; do (cd "$D/${f%/*}" && sha256sum -c --quiet "${f##*/}") || stop "a program of ${f%/*} changed"; done
for pair in stage420/read420.py:fe8cf463afd5 stage420/style420.py:d836fdfe36e7 stage420/warm.py:554f7c5bbcae stage409b/layers409.py:bcf613529532 stage406/read406.py:6a46f8b67c24 stage400/read400.py:3bec8d4ddf11 stage384/read384.py:1a04d9eb9c43 \
    stage260/score260.py:1b4d75bfdf3e stage187/code_to_code.py:161ddf192cb7 stage304/quick/bias304.py:cc98d4b877ca stage90/panel_check.py:92e7c6423f08; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
echo "$(date '+%F %T') START stage 503 on $(hostname); rules $(sha256sum $H/RULES.md | cut -c1-12)"
[ -e "$O/answer.json" ] && [ -s "$O/recount.txt" ] && { echo "$(date '+%F %T') done before this start"; echo "$(date '+%F %T') JOB DONE"; exit 0; }
bash $H/train503.sh || stop "the training"

card=${CUDA_VISIBLE_DEVICES-all}
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$H:$D/stage420:$D/stage481:$D/stage476:$D/stage418u:$D/stage415:$D/stage409b:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage410:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
piece() { # PROGRAM WHAT ARGS...
    local name=${1}_$2; mkdir -p "$O/logs"
    [ -e "$O/logs/$name.done" ] && return 0
    python $H/$1.py $2 $O --adni $A "${@:3}" > "$O/logs/$name.log" 2>&1 || { echo "$1 $2 FAILED: $(tail -n 1 "$O/logs/$name.log" | cut -c1-300)"; return 1; }
    touch "$O/logs/$name.done"; echo "$(date '+%F %T') $1 $2: $(tail -n 1 "$O/logs/$name.log" | cut -c1-200)"
}
export CUDA_VISIBLE_DEVICES=
piece score503 codes || stop "a piece failed"
if [ "$card" = all ]; then (unset CUDA_VISIBLE_DEVICES; piece score503 style --jobs 3) & else CUDA_VISIBLE_DEVICES=$card piece score503 style --jobs 3 & fi; one=$!
piece score503 trips --jobs 6 & two=$!
{ piece recount503 count --jobs 4 && piece score503 count --jobs 3; } & three=$!
bad=0; for p in $one $two $three; do wait $p || bad=1; done; [ $bad = 0 ] || stop "a piece failed"
piece score503 answer && piece recount503 compare || stop "a piece failed"
n=$(cat $O/*.txt $O/*.json $O/curves/*.json $O/style_run/*.json $O/logs/*.log 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true); [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
echo "$(date '+%F %T') $(tail -n 1 "$O/recount.txt" | cut -c1-60)"
echo "$(date '+%F %T') JOB DONE"
