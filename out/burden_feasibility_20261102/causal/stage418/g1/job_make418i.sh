#!/bin/bash
# Stage 418 (rules: RULES_I.md): processor job, attempt G1: the changed scans, no graphics card.   bash out/burden_feasibility_20261102/stage418i/job_make418i.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni H=$D/stage418i O=$D/adni/stage418i
say() { echo "$(date '+%F %T') $*"; }
mkdir -p "$O"/{logs,parts} || { say "JOB FAILED: no folder"; exit 0; }
stop() { say "JOB FAILED: $*"; exit 0; }
clean() { [ "$(cat "$O"/result* "$O"/logs/*.log 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}')" = 0 ] || stop "an output holds a subject ID"; }
(cd "$H" && sha256sum -c --quiet frozen_i.sha256) || stop "a frozen file changed"
for pair in stage409b/layers409.py:bcf613529532 stage90/panel_check.py:92e7c6423f08 stage384/read384.py:1a04d9eb9c43 stage355/spots355.py:c69f6529f12f stage340/spot340.py:3c23bb5a72d7 stage343/spots343.py:88c5921f8e9f \
    stage330/window330.py:4ae52d88c660 stage260/score260.py:1b4d75bfdf3e stage187/code_to_code.py:161ddf192cb7 stage364/banks.sha256:d1ec770d34d4 adni/stage340/place.json:da16d7601f53; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
T=${S418_THREADS:-12}
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000 S409_PROCS=${S409_PROCS:-12}
export PYTHONPATH=$H:$D/stage409b:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage384:$D/stage90:$D:out/regional_pilot_20261028/shim:.
say "START stage 418, attempt G1: the changed scans, on $(hostname); rules sha256 $(sha256sum "$H/RULES_I.md" | cut -c1-12)"
for x in "input:three levels turned up" "input_plain:three levels"; do
    F=${x%%:*} KIND=${x#*:}
    [ -e "$O/$F/DONE" ] && continue
    mkdir -p "$O/$F"
    OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T timeout -k 10 7200 python "$H/make418.py" "$KIND" --adni "$A" --out "$O/$F" > "$O/logs/make_$F.log" 2>&1 || stop "make: $(tail -n 1 "$O/logs/make_$F.log" | cut -c1-250)"
    grep -q "^MAKE DONE" "$O/logs/make_$F.log" || stop "make: $(tail -n 1 "$O/logs/make_$F.log" | cut -c1-250)"
    clean
    (cd "$O/$F" && sha256sum about.json where_*.npy {train,val,test}_{t1,flair}.npy > scans.sha256 && touch DONE) || stop "checksums"
    grep -E '"(kind|channels)"' "$O/$F/about.json" | head -n 2
done
say "JOB DONE"
