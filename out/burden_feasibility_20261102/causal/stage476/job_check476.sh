#!/bin/bash
# Stage 476 (rules: RULES.md), one processor job: the check without training (no argument), or the scoring of the one trained network (argument: F or I).
#   bash out/burden_feasibility_20261102/stage476/job_check476.sh [F|I]
# Files with one row a person stay in adni/stage476 on the cluster. Always exits 0; the last line says how it ended. A pod that starts again keeps the pieces that are done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage476 NET=${1:-}
O=$A/stage476${NET:+/net$NET}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
(cd $H && sha256sum -c --quiet frozen.sha256) || stop "a frozen file changed"
(cd $D/stage418u && sha256sum -c --quiet frozen_u.sha256) || stop "stage 418u's programs changed"
(cd $A/stage418p && sha256sum -c --quiet targets_local.npz.sha256 shared_local.npz.sha256) || stop "attempt 25's numbers changed"
for pair in stage420/read420.py:fe8cf463afd5 stage409b/layers409.py:bcf613529532 stage406/read406.py:6a46f8b67c24 stage400/read400.py:3bec8d4ddf11 stage384/read384.py:1a04d9eb9c43 stage260/score260.py:1b4d75bfdf3e \
    stage187/code_to_code.py:161ddf192cb7 stage304/quick/bias304.py:cc98d4b877ca stage90/panel_check.py:92e7c6423f08; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
mkdir -p $O/logs
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
export PYTHONPATH=$H:$D/stage418u:$D/stage420:$D/stage415:$D/stage409b:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage410:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
echo "$(date '+%F %T') START stage 476, ${NET:-the check} on $(hostname); rules $(sha256sum $H/RULES.md | cut -c1-12)"
step() { # THREADS COMMAND ARGS...
    [ -e "$O/logs/$2.done" ] && return 0
    OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 python $H/check476.py "$2" $O --adni $A "${@:3}" > "$O/logs/$2.log" 2>&1 || { echo "$2 FAILED: $(tail -n 1 "$O/logs/$2.log" | cut -c1-300)"; return 1; }
    touch "$O/logs/$2.done"; echo "$(date '+%F %T') $2: $(tail -n 1 "$O/logs/$2.log" | cut -c1-200)"
}
if [ -z "$NET" ]; then
    step 12 make & a=$!
    (step 8 inner && step 4 codes) & b=$!
    wait $a; a=$?; wait $b; b=$?
    [ $a$b = 00 ] || stop "a step failed"
else
    step 8 codes --net "$A/stage476/exports/adni_n4_96_codebatch_predict0_aimpairs476${NET}_c512_20k_j1p5_aeenc_scanonly_s42_step$(printf %05d "${S476_STEP:-20000}").npz" || stop "a step failed"
fi
step 1 reads --jobs 16 & a=$!
step 1 count --jobs 8 & b=$!
wait $a; a=$?; wait $b; b=$?
[ $a$b = 00 ] || stop "a step failed"
step 1 protocol --jobs 16 || stop "a step failed"
step 2 "${NET:+net}rule" || stop "a step failed"
n=$(cat $O/*.txt $O/*.json $O/logs/*.log 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true); [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
echo "$(date '+%F %T') $(sed -n "$([ -z "$NET" ] && echo 3 || echo 1)p" "$O/${NET:+net}rule.txt")"
echo "$(date '+%F %T') JOB DONE"
