#!/bin/bash
# Stage 364 (rules: causal/stage364/NOTES.md): one CPU job after the twelfth run, nothing trained.   bash out/burden_feasibility_20261102/stage364/job_score364.sh
# Reads the pilot's four runs again and the twelve new ones, applies the rule, counts again. The result gets its name only when every gate has passed. Always exits 0; the last line says how it ended.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage364 O=$D/adni/stage364
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
for pair in stage364/score364.py:0cd6098dc7f3 stage364/recount364.py:f7e16e2fa2c0 stage355/pilot355.py:2d7a858535a8 stage355/next355.py:36f532ef7bf4 stage355/spots355.py:c69f6529f12f stage345/score345.py:50ed14697e87 \
    stage345/recount345.py:8aac0f8b58df stage343/spots343.py:88c5921f8e9f stage340/spot340.py:3c23bb5a72d7 stage340/again340.py:f8fbf1dfc454 stage330/window330.py:4ae52d88c660 stage305/score305.py:2eef42049537 \
    stage281/core281.py:f670bf5e227f stage260/score260.py:1b4d75bfdf3e stage187/code_to_code.py:161ddf192cb7; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
[ -e "$O/STOP" ] && stop "the stage was stopped"
SIDE=${S364_SIDE:-4} T=${S364_THREADS:-4}
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T A O H
export PYTHONPATH=$H:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:out/regional_pilot_20261028/shim:.
RUNS=$(for s in 1 2 3; do echo con_32_s$s ae_32_s$s con_32x4_s$s ae_32x4_s$s; done | xargs)
echo "$(date '+%F %T') START stage 364, score, on $(hostname)"
[ -e "$O/DONE_score" ] && { echo "$(date '+%F %T') JOB DONE score (done before this start)"; exit 0; }
for t in $RUNS; do [ -e "$O/DONE_$t" ] || stop "$t is not done: nothing is read before all twelve are"; done
mkdir -p "$O"/{logs,parts}
one() {
    [ -e "$O/parts/$1.npz" ] && return 0
    python "$H/score364.py" read "$O/parts/$1.tmp.npz" "$1" --adni "$A" > "$O/logs/read_$1.log" 2>&1 && mv "$O/parts/$1.tmp.npz" "$O/parts/$1.npz"
}
export -f one
xargs -n 1 -P "$SIDE" bash -c 'one "$1"' _ <<< "con_32_s42 ae_32_s42 con_32x4_s42 ae_32x4_s42 $RUNS"
for t in con_32_s42 ae_32_s42 con_32x4_s42 ae_32x4_s42 $RUNS; do [ -e "$O/parts/$t.npz" ] || stop "read $t: $(tail -n 1 "$O/logs/read_$t.log" | cut -c1-200)"; done
echo "$(date '+%F %T') all codes are read"
mkdir -p "$O/hidden"
python "$H/score364.py" rule "$O/hidden/result.json" --adni "$A" > "$O/hidden/result.txt" 2> "$O/logs/rule.log" || stop "rule: $(tail -n 1 "$O/logs/rule.log" | cut -c1-200)"
grep -q '^NOTHING IS READ' "$O/hidden/result.txt" && { cat "$O/hidden/result.txt"; stop "a gate does not pass"; }
# one thread a process: stage 355 saw this reader's matrix step crawl here with more
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python "$H/recount364.py" "$O/hidden/result.json" --adni "$A" --procs $((SIDE * T)) > "$O/logs/recount.log" 2>&1
[ "$(tail -n 1 "$O/logs/recount.log")" = 'RECOUNT AGREES' ] || stop "the recount: $(tail -n 2 "$O/logs/recount.log" | tr '\n' ' ' | cut -c1-300)"
[ "$(cat "$O"/hidden/* "$O"/logs/*.log "$O"/curves/*.json 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}')" = 0 ] || stop "an output holds a subject ID"
mv "$O/hidden/result.json" "$O/result.json" && mv "$O/hidden/result.txt" "$O/result.txt" && touch "$O/DONE_score"
echo "$(date '+%F %T') JOB DONE score"
