#!/bin/bash
# Stage 418 (rules: RULES_G.md): processor job, attempt E, no graphics card.   bash out/burden_feasibility_20261102/stage418g/job418g.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni H=$D/stage418g F=$D/adni/stage418f O=$D/adni/stage418g
say() { echo "$(date '+%F %T') $*"; }
mkdir -p "$O"/{logs,parts} || { say "JOB FAILED: no folder"; exit 0; }
[ -e "$O/DONE" ] && { say "JOB DONE (before this start)"; exit 0; }
[ -e "$O/STOP" ] && { say "JOB FAILED: stopped before: $(cat "$O/STOP")"; exit 0; }
stop() { echo "$*" > "$O/STOP"; say "JOB FAILED: $*"; exit 0; }
clean() { [ "$(cat "$O"/result* "$O"/logs/*.log 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}')" = 0 ] || stop "an output holds a subject ID"; }
(cd "$H" && sha256sum -c --quiet frozen_g.sha256) || stop "a frozen file changed"
for pair in stage409b/layers409.py:bcf613529532 stage90/panel_check.py:92e7c6423f08 stage384/read384.py:1a04d9eb9c43 stage355/spots355.py:c69f6529f12f stage340/spot340.py:3c23bb5a72d7 stage343/spots343.py:88c5921f8e9f \
    stage330/window330.py:4ae52d88c660 stage260/score260.py:1b4d75bfdf3e stage187/code_to_code.py:161ddf192cb7 stage364/banks.sha256:d1ec770d34d4 adni/stage340/place.json:da16d7601f53; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
timeout 1200 bash -c 'cd "$A/stage355" && sha256sum -c --quiet ../../stage364/banks.sha256' > "$O/logs/banks.log" 2>&1 || stop "the scans are not stage 364's"
T=${S418_THREADS:-12}
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000 S409_PROCS=${S409_PROCS:-12}
export PYTHONPATH=$H:$D/stage409b:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage384:$D/stage90:$D:out/regional_pilot_20261028/shim:.
say "START stage 418, attempt E, on $(hostname); rules sha256 $(sha256sum "$H/RULES_G.md" | cut -c1-12)"
run() { # NAME THREADS COMMAND...: once
    local name=$1 t=$2; shift 2
    [ -e "$O/parts/$name.done" ] && return
    OMP_NUM_THREADS=$t OPENBLAS_NUM_THREADS=$t MKL_NUM_THREADS=$t timeout -k 10 7200 python "$H/one418.py" "$@" --adni "$A" --out "$O" --first "$A/stage418e" --draws "$F" > "$O/logs/$name.log" 2>&1 || stop "$name: $(tail -n 1 "$O/logs/$name.log" | cut -c1-250)"
    clean
    grep -q "$(case $1 in place) echo '^PLACE DONE' ;; draw) echo '^DRAW DONE' ;; rule*) echo '^RULE DONE' ;; *) echo '^PART DONE' ;; esac)" "$O/logs/$name.log" || stop "$name: $(grep -m1 -E '^(STOP|CHECK FAILS)' "$O/logs/$name.log" || tail -n 1 "$O/logs/$name.log" | cut -c1-250)"
    touch "$O/parts/$name.done"; say "$name done"
}
run quick "$T" quick
run first "$T" first
run rule 2 rule
grep -E "^ATTEMPT" "$O/result.txt"
for ((n = 0; n < 240; n++)); do [ -e "$F/DONE" ] || [ -e "$F/STOP" ] && break; sleep 30; done
[ -e "$F/DONE" ] || stop "the fresh draws are not finished: $(cat "$F/STOP" 2> /dev/null)"
for w in 8 5 10; do
    run fresh$w "$T" fresh --which $w
    run rule_after$w 2 rule
done
touch "$O/DONE"
say "JOB DONE"
