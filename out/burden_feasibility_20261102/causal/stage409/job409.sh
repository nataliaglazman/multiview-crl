#!/bin/bash
# Stage 409 (rules: causal/stage409/RULES.md), the one GPU job: 32 drawn ADNI spots in the layers before the code. Nothing is trained.   bash out/burden_feasibility_20261102/stage409b/job409.sh
# Second version: the first job hung in a described-only step (NOTES.md). Files with one row a person stay in adni/stage409b on the cluster. Always exits 0; the last line says how it ended.
# The three questions come first; their answer is printed and saved before anything else starts. Every part is a program of its own with its own time limit; a part that breaks off is named, the rest goes on.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage409b H=$D/stage409b
say() { echo "$(date '+%F %T') $*"; }
mkdir -p "$O"/{logs,parts} || { say "JOB FAILED: no folder"; exit 0; }
[ -e "$O/DONE" ] && { say "JOB DONE (before this start)"; exit 0; }
[ -e "$O/STOP" ] && { say "JOB FAILED: stopped before: $(cat "$O/STOP")"; exit 0; }
stop() { echo "$*" > "$O/STOP"; say "JOB FAILED: $*"; exit 0; }
MOST=${S409_MOST:-2460} STEP=${S409_STEP:-300} STILL=${S409_STILL:-480}   # seconds: all machines together (the first job used 1,000); one described part; without progress
( while kill -0 $$ 2> /dev/null; do sleep 10; echo 10 >> "$O/seconds"; done ) &
clock=$!; trap 'kill $clock 2> /dev/null' EXIT
left() { echo $((MOST - $(awk '{s += $1} END {print s + 0}' "$O/seconds" 2> /dev/null || echo 0))); }
why() { tail -n 1 "$1" | cut -c1-250; }
go() { # SECONDS LOG COMMAND...: 0 if it ends well; 124 if stopped: its time is over, the job's time is over (3 minutes are kept for the answer), or its log has stood still
    local most=$1 log=$2 t0=$SECONDS pid reason=""; shift 2
    setsid "$@" > "$log" 2>&1 & pid=$!
    while kill -0 $pid 2> /dev/null; do
        sleep 2
        ((SECONDS - t0 > most)) && reason="its $most seconds are over"
        (($(left) < 60)) && reason="the job's time is over"
        (($(date +%s) - $(stat -c %Y "$log") > STILL)) && reason="no progress for $STILL seconds"
        [ -n "$reason" ] && { kill -- -$pid 2> /dev/null; sleep 3; kill -9 -- -$pid 2> /dev/null; wait $pid 2> /dev/null; echo "stopped: $reason" >> "$log"; return 124; }
    done
    wait $pid
}
(($(left) > 300)) || stop "the time is used up"
(cd "$H" && sha256sum -c --quiet frozen.sha256) || stop "a frozen file of stage 409 changed"
for pair in stage90/panel_check.py:92e7c6423f08 stage384/read384.py:1a04d9eb9c43 stage355/spots355.py:c69f6529f12f stage340/spot340.py:3c23bb5a72d7 stage343/spots343.py:88c5921f8e9f \
    stage330/window330.py:4ae52d88c660 stage260/score260.py:1b4d75bfdf3e stage187/code_to_code.py:161ddf192cb7 stage364/banks.sha256:d1ec770d34d4; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
go 400 "$O/logs/banks.log" bash -c 'cd "$A/stage355" && sha256sum -c --quiet ../../stage364/banks.sha256' || stop "C1: the scans are not stage 364's, or the check took too long"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
export PYTHONPATH=$H:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage384:$D/stage90:$D:out/regional_pilot_20261028/shim:.
say "START stage 409, second job, on $(hostname); rules sha256 $(sha256sum "$H/RULES.md" | cut -c1-12); $(left) s left"
go 200 "$O/logs/modules.log" python -c '
import importlib
for m in ("layers409:stage409b", "spots355:stage355", "spot340:stage340", "read384:stage384", "score260:stage260", "code_to_code:stage187", "panel_check:stage90"):
    m, d = m.split(":")
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)' || stop "a module comes from another place: $(why "$O/logs/modules.log")"
[ -n "${S409_TRAIN:-}" ] || { nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; python -c 'import torch; assert torch.cuda.is_available()' || stop "no GPU"; }
clean() { [ "$(cat "$O"/result.* "$O"/logs/*.log 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}')" = 0 ] || stop "an output holds a subject ID"; }
answer() { # the rule, and the second program, on what is there
    rm -f "$O"/result.*
    go 150 "$O/logs/rule.log" python "$H/layers409.py" rule --adni "$A" --out "$O" || stop "rule: $(why "$O/logs/rule.log")"
    clean
    grep -q "^CHECK FAILS" "$O/result.txt" && stop "$(grep -m1 "^CHECK FAILS" "$O/result.txt")"
    go 200 "$O/logs/recount.log" python "$H/recount409.py" --adni "$A" --out "$O"
    [ "$(tail -n 1 "$O/logs/recount.log")" = "RECOUNT AGREES" ] || stop "C6: $(why "$O/logs/recount.log")"
}
[ -e "$O/parts/quick.done" ] || { go 400 "$O/logs/quick.log" python "$H/layers409.py" quick --adni "$A" --out "$O" && grep -q "PART DONE" "$O/logs/quick.log" || stop "the 8-person pass: $(why "$O/logs/quick.log")"; touch "$O/parts/quick.done"; say "8-person pass done"; }
[ -e "$O/parts/three.done" ] || { go 2000 "$O/logs/three.log" python "$H/layers409.py" three --adni "$A" --out "$O" && grep -q "PART DONE" "$O/logs/three.log" || stop "the three questions: $(why "$O/logs/three.log")"; touch "$O/parts/three.done"; }
if [ ! -e "$O/parts/answer.done" ]; then
    answer
    cp "$O/result.txt" "$O/answer_first.txt"; cp "$O/result.json" "$O/answer_first.json"; touch "$O/parts/answer.done"
fi
say "THE THREE QUESTIONS ARE ANSWERED:"; head -n 6 "$O/answer_first.txt"
for p in scan last patterns windows windowsread windows128 windowsread128 ae x4con x4ae x4start x4patterns; do
    [ -e "$O/parts/$p.done" ] && continue
    case $p in windowsread*) [ -e "$O/parts/${p/read/}.done" ] || continue ;; esac
    (($(left) > 150)) || { say "no time left for $p"; continue; }
    if go "$STEP" "$O/logs/$p.log" python "$H/layers409.py" $p --adni "$A" --out "$O" && grep -q "PART DONE" "$O/logs/$p.log"; then touch "$O/parts/$p.done"; say "$p done"
    else
        say "$p is missing: $(why "$O/logs/$p.log")"
        grep -ohE "STOP: C[0-9].*" "$O/logs/$p.log" | sed 's/^STOP: //' >> "$O/parts/checks_failed"; [ -s "$O/parts/checks_failed" ] || rm -f "$O/parts/checks_failed"
    fi
done
answer
touch "$O/DONE"
say "JOB DONE; $(left) s left; missing: $(for p in scan last patterns windows windowsread windows128 windowsread128 ae x4con x4ae x4start x4patterns; do [ -e "$O/parts/$p.done" ] || echo -n "$p "; done)"
