#!/bin/bash
# Stage 418 (rules: RULES_N3.md): processor job, new splits, question 2: the numbers that the code must say, no graphics card.   bash out/burden_feasibility_20261102/stage418n3/job_make418n3.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni H=$D/stage418n3 O=$D/adni/stage418n3
say() { echo "$(date '+%F %T') $*"; }
mkdir -p "$O"/{logs,parts} || { say "JOB FAILED: no folder"; exit 0; }
stop() { say "JOB FAILED: $*"; exit 0; }
clean() { [ "$(cat "$O"/result* "$O"/logs/*.log 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}')" = 0 ] || stop "an output holds a subject ID"; }
(cd "$H" && sha256sum -c --quiet frozen_n3.sha256) || stop "a frozen file changed"
for pair in stage409b/layers409.py:bcf613529532 stage90/panel_check.py:92e7c6423f08 stage384/read384.py:1a04d9eb9c43 stage355/spots355.py:c69f6529f12f stage340/spot340.py:3c23bb5a72d7 stage343/spots343.py:88c5921f8e9f \
    stage330/window330.py:4ae52d88c660 stage260/score260.py:1b4d75bfdf3e stage187/code_to_code.py:161ddf192cb7 stage364/banks.sha256:d1ec770d34d4 stage406/read406.py:6a46f8b67c24 stage400/read400.py:3bec8d4ddf11; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export S418_PATTERNS=${S418_PATTERNS:-256}   # RULES_N3.md, 1; the tests set their own
[[ "$S418_PATTERNS" =~ ^(32|128|256)$ ]] || stop "the number of patterns is missing"
T=${S418_THREADS:-12}
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000 S409_PROCS=${S409_PROCS:-12}
export PYTHONPATH=$H:$D/stage409b:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage410:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
say "START stage 418, new splits, question 2: the targets, on $(hostname); rules sha256 $(sha256sum "$H/RULES_N3.md" | cut -c1-12)"
for KIND in a b; do
    F=targets_$KIND.npz
    (cd "$O" && sha256sum -c --quiet $F.sha256 2> /dev/null) && continue
    OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T timeout -k 10 7200 python "$H/targets418.py" local --adni "$A/stage418n2/$KIND" --out "$O/$F" > "$O/logs/make_$KIND.log" 2>&1 || stop "targets: $(tail -n 1 "$O/logs/make_$KIND.log" | cut -c1-250)"
    grep -q "^TARGETS DONE" "$O/logs/make_$KIND.log" || stop "targets: $(tail -n 1 "$O/logs/make_$KIND.log" | cut -c1-250)"
    clean
    (cd "$O" && sha256sum $F > $F.sha256) || stop "checksums"
done
say "JOB DONE"
