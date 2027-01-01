#!/bin/bash
# Stage 418 (rules: RULES_SCATTER.md): spots at a random place in every person. Processor job, nothing trained, no graphics card.   bash out/burden_feasibility_20261102/stage418s/job418s.sh
# Files with one row a person stay in adni/stage418s. Always exits 0; the last line says how it ended.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni H=$D/stage418s O=$D/adni/stage418s
say() { echo "$(date '+%F %T') $*"; }
mkdir -p "$O"/{logs,parts} || { say "JOB FAILED: no folder"; exit 0; }
[ -e "$O/DONE" ] && { say "JOB DONE (before this start)"; exit 0; }
[ -e "$O/STOP" ] && { say "JOB FAILED: stopped before: $(cat "$O/STOP")"; exit 0; }
stop() { echo "$*" > "$O/STOP"; say "JOB FAILED: $*"; exit 0; }
clean() { [ "$(cat "$O"/result* "$O"/logs/*.log "$O"/draw.json 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}')" = 0 ] || stop "an output holds a subject ID"; }
(cd "$H" && sha256sum -c --quiet frozen_s.sha256) || stop "a frozen file changed"
for pair in stage409b/layers409.py:bcf613529532 stage90/panel_check.py:92e7c6423f08 stage384/read384.py:1a04d9eb9c43 stage355/spots355.py:c69f6529f12f stage340/spot340.py:3c23bb5a72d7 stage343/spots343.py:88c5921f8e9f \
    stage330/window330.py:4ae52d88c660 stage260/score260.py:1b4d75bfdf3e stage187/code_to_code.py:161ddf192cb7 stage364/banks.sha256:d1ec770d34d4 stage406/read406.py:6a46f8b67c24 stage400/read400.py:3bec8d4ddf11; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
timeout 1200 bash -c 'cd "$A/stage355" && sha256sum -c --quiet ../../stage364/banks.sha256' > "$O/logs/banks.log" 2>&1 || stop "the scans are not stage 364's"
[ "$(sha256sum "$A/stage355/place.json" | cut -c1-12)" = 8ebd35b20030 ] || stop "stage 355's contrasts changed"
T=${S418_THREADS:-12}
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000 S409_PROCS=${S409_PROCS:-12}
export PYTHONPATH=$H:$D/stage409b:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage410:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
say "START stage 418, scattered draw, on $(hostname); rules sha256 $(sha256sum "$H/RULES_SCATTER.md" | cut -c1-12)"
run() { # PART THREADS LAST_LINE: once
    [ -e "$O/parts/$1.done" ] && return
    OMP_NUM_THREADS=$2 OPENBLAS_NUM_THREADS=$2 MKL_NUM_THREADS=$2 timeout -k 10 10800 python "$H/scatter418.py" $1 --adni "$A" --out "$O" --procs 16 > "$O/logs/$1.log" 2>&1 || stop "$1: $(tail -n 1 "$O/logs/$1.log" | cut -c1-250)"
    clean
    grep -q "^$3 DONE" "$O/logs/$1.log" || stop "$1: $(grep -m1 -E '^(STOP|CHECK FAILS)' "$O/logs/$1.log" || tail -n 1 "$O/logs/$1.log" | cut -c1-250)"
    touch "$O/parts/$1.done"; say "$1 done"
}
run draw 1 DRAW
run read "$T" PART
run rule 2 RULE
touch "$O/DONE"
say "JOB DONE"
