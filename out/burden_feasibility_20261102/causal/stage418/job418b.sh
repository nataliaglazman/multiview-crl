#!/bin/bash
# Stage 418, attempt C (rules: AMENDMENT.md): one processor job, nothing trained, no graphics card.   bash out/burden_feasibility_20261102/stage418b/job418b.sh
# Files with one row a person stay in adni/stage418b on the cluster. Always exits 0; the last line says how it ended.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage418b H=$D/stage418b F=$D/adni/stage418
say() { echo "$(date '+%F %T') $*"; }
mkdir -p "$O"/{logs,parts} || { say "JOB FAILED: no folder"; exit 0; }
[ -e "$O/DONE" ] && { say "JOB DONE (before this start)"; exit 0; }
[ -e "$O/STOP" ] && { say "JOB FAILED: stopped before: $(cat "$O/STOP")"; exit 0; }
stop() { echo "$*" > "$O/STOP"; say "JOB FAILED: $*"; exit 0; }
(cd "$H" && sha256sum -c --quiet frozen_b.sha256) || stop "a frozen file of stage 418b changed"
for pair in stage409b/layers409.py:bcf613529532 stage90/panel_check.py:92e7c6423f08 stage384/read384.py:1a04d9eb9c43 stage355/spots355.py:c69f6529f12f stage340/spot340.py:3c23bb5a72d7 \
    stage260/score260.py:1b4d75bfdf3e stage187/code_to_code.py:161ddf192cb7 stage364/banks.sha256:d1ec770d34d4; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
timeout 1200 bash -c 'cd "$A/stage355" && sha256sum -c --quiet ../../stage364/banks.sha256' > "$O/logs/banks.log" 2>&1 || stop "1: the scans are not stage 364's, or the check took too long"
T=${S418_THREADS:-12}
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
export S409_PROCS=${S409_PROCS:-12}
export PYTHONPATH=$H:$D/stage409b:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage384:$D/stage90:$D:out/regional_pilot_20261028/shim:.
say "START stage 418, attempt C, on $(hostname); rules sha256 $(sha256sum "$H/AMENDMENT.md" | cut -c1-12)"
clean() { [ "$(cat "$O"/result.* "$O"/logs/*.log 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}')" = 0 ] || stop "an output holds a subject ID"; }
for p in test quick c rule; do
    [ $p != rule ] && [ -e "$O/parts/$p.done" ] && continue
    timeout -k 10 "${S418_STEP:-5400}" python "$H/predict418.py" $p --adni "$A" --out "$O" --first "$F" > "$O/logs/$p.log" 2>&1 || stop "$p: $(tail -n 1 "$O/logs/$p.log" | cut -c1-250)"
    clean
    touch "$O/parts/$p.done"; say "$p done"
done
[ "$(tail -n 1 "$O/logs/rule.log")" = "RULE DONE" ] || stop "$(grep -m1 "CHECK FAILS" "$O/result.txt")"
touch "$O/DONE"
say "JOB DONE"
