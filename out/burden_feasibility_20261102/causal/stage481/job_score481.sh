#!/bin/bash
# Stage 481 (rules: RULES.md), one processor job.   bash out/burden_feasibility_20261102/stage481/job_score481.sh step|net
#   step: how far down the weakly shared patterns go (pull.txt, for the training), then stage 474's step on the agnostic network we have (question 1).     net: the new network (questions 2 and 3).
# Files with one row a person stay in adni/stage481/local on the cluster. Always exits 0; the last line says how it ended. A pod that starts again keeps the pieces that are done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage481 WHAT=${1:?step or net}
O=$A/stage481
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case "$WHAT" in step | net) ;; *) stop "unknown: $WHAT" ;; esac
(cd $H && sha256sum -c --quiet frozen.sha256) || stop "a frozen file changed"
(cd $D/stage476 && sha256sum -c --quiet frozen.sha256) || stop "stage 476's programs changed"
(cd $D/stage418u && sha256sum -c --quiet frozen_u.sha256) || stop "stage 418u's programs changed"
for pair in stage420/read420.py:fe8cf463afd5 stage409b/layers409.py:bcf613529532 stage406/read406.py:6a46f8b67c24 stage400/read400.py:3bec8d4ddf11 stage384/read384.py:1a04d9eb9c43 stage260/score260.py:1b4d75bfdf3e \
    stage187/code_to_code.py:161ddf192cb7 stage304/quick/bias304.py:cc98d4b877ca stage90/panel_check.py:92e7c6423f08; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
mkdir -p $O/logs
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
export PYTHONPATH=$H:$D/stage476:$D/stage418u:$D/stage420:$D/stage415:$D/stage409b:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage410:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
echo "$(date '+%F %T') START stage 481, $WHAT on $(hostname); rules $(sha256sum $H/RULES.md | cut -c1-12)"
piece() { # THREADS PROGRAM WHAT ARGS...
    local name=${WHAT}_${2}_${3:-all}
    [ -e "$O/logs/$name.done" ] && return 0
    OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 python $H/$2.py ${3:+"$3"} $O --adni $A "${@:4}" > "$O/logs/$name.log" 2>&1 || { echo "$2 $3 FAILED: $(tail -n 1 "$O/logs/$name.log" | cut -c1-300)"; return 1; }
    touch "$O/logs/$name.done"; echo "$(date '+%F %T') $2 $3: $(tail -n 1 "$O/logs/$name.log" | cut -c1-200)"
}
NEW=()
if [ "$WHAT" = step ]; then
    piece 12 pull481 "" || stop "a piece failed"
    echo "$(date '+%F %T') $(head -n 1 $O/pull.txt)"
else
    NEW=(--new "$O/exports/adni_n4_96_codebatch_predict0_aimalign481_c512_20k_j1p5_aeenc_scanonly_s42_step$(printf %05d "${S476_STEP:-20000}").npz")
    [ -s "${NEW[1]}" ] && [ -e "$O/DONE_B42" ] || stop "the new network is not there"
fi
piece 8 score481 codes "${NEW[@]}" || stop "a piece failed"
piece 1 score481 reads --jobs 16 || stop "a piece failed"
piece 1 score481 trips --jobs 16 || stop "a piece failed"
[ "$WHAT" = step ] || piece 1 score481 protocol --jobs 16 || stop "a piece failed"
piece 2 score481 "$WHAT" || stop "a piece failed"
piece 1 recount481 "$WHAT" "${NEW[@]}" --jobs 16 || stop "the second program stopped"
n=$(cat $O/*.txt $O/*.json $O/logs/*.log 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true); [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
echo "$(date '+%F %T') $(tail -n 1 "$O/recount_$WHAT.txt" | cut -c1-60)"
echo "$(date '+%F %T') JOB DONE"
