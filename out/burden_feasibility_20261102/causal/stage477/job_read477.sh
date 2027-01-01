#!/bin/bash
# Stage 477 (rules: RULES.md), reading, without a graphics card, nothing trained.   bash out/burden_feasibility_20261102/stage477/job_read477.sh look|all
# look: arm C's first copy only, for its stop rule. all: after every run has ended; the result gets its name only when every check has passed and the second program agrees. Always exits 0; the last line says how it ended.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage477 O=$D/adni/stage477 what=${1:?look or all}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
(cd "$H" && sha256sum -c --quiet frozen_3.sha256) || stop "a frozen file changed"
for pair in stage364/recount364.py:f7e16e2fa2c0 stage355/spots355.py:c69f6529f12f stage345/score345.py:50ed14697e87 stage345/recount345.py:8aac0f8b58df stage343/spots343.py:88c5921f8e9f stage340/spot340.py:3c23bb5a72d7 \
    stage330/window330.py:4ae52d88c660 stage305/score305.py:2eef42049537 stage281/core281.py:f670bf5e227f stage260/score260.py:1b4d75bfdf3e stage187/code_to_code.py:161ddf192cb7; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
SIDE=${S477_SIDE:-6} T=${S477_THREADS:-4}
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T A O H
export PYTHONPATH=$H:$D/stage364:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:out/regional_pilot_20261028/shim:.
mkdir -p "$O"/{logs,parts}
echo "$(date '+%F %T') START stage 477, $what, on $(hostname)"
if [ "$what" = look ]; then
    [ -e "$O/DONE_C1" ] || stop "C1 has not ended well"
    python "$H/read477.py" look "$O" --adni "$A" > "$O/logs/look.log" 2>&1 || stop "look: $(tail -n 1 "$O/logs/look.log" | cut -c1-250)"
    [ "$(grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' "$O/look.txt" "$O/logs/look.log" | awk -F: '{s += $2} END {print s}')" = 0 ] || stop "an output holds a subject ID"
    cat "$O/look.txt"; grep -qE '^(GO ON|STOP)$' "$O/look.txt" || stop "a check does not pass"
    echo "$(date '+%F %T') JOB DONE look"; exit 0
fi
[ -e "$O/DONE_read" ] && { echo "$(date '+%F %T') JOB DONE read (done before this start)"; exit 0; }
runs=$(cd "$O" && ls DONE_[ABCD][123] | sed 's/DONE_//' | xargs)
for t in A1 A2 A3 B1 B2 B3; do [[ " $runs " == *" $t "* ]] || stop "$t is not done: nothing is read before all copies of A and B are"; done
all="$runs U1 U2 U3 NA42 NA1 NA2 NB42 NB1 NB2 ND42"
one() { [ -e "$O/parts/$1.npz" ] || python "$H/read477.py" read "$1" "$O" --adni "$A" > "$O/logs/read_$1.log" 2>&1; }
export -f one
xargs -n 1 -P "$SIDE" bash -c 'one "$1"' _ <<< "$all"
for t in $all; do [ -e "$O/parts/$t.npz" ] || stop "read $t: $(tail -n 1 "$O/logs/read_$t.log" | cut -c1-200)"; done
echo "$(date '+%F %T') all codes are read: $runs"
mkdir -p "$O/hidden"
python "$H/read477.py" rule "$O/hidden/result.json" "$O" --adni "$A" > "$O/hidden/result.txt" 2> "$O/logs/rule.log" || stop "rule: $(tail -n 1 "$O/logs/rule.log" | cut -c1-200)"
grep -q '^NOTHING IS READ' "$O/hidden/result.txt" && { cat "$O/hidden/result.txt"; stop "a check does not pass"; }
# one thread a process: stage 355 saw this reader's matrix step crawl here with more
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python "$H/recount477.py" "$O/hidden/result.json" "$O" --adni "$A" --procs $((SIDE * T)) > "$O/logs/recount.log" 2>&1
[ "$(tail -n 1 "$O/logs/recount.log")" = 'RECOUNT AGREES' ] || stop "the recount: $(tail -n 2 "$O/logs/recount.log" | tr '\n' ' ' | cut -c1-300)"
[ "$(cat "$O"/hidden/* "$O"/logs/{read_*,rule,recount}.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}')" = 0 ] || stop "an output holds a subject ID"
mv "$O/hidden/result.json" "$O/result.json" && mv "$O/hidden/result.txt" "$O/result.txt" && touch "$O/DONE_read"
echo "$(date '+%F %T') JOB DONE read"
