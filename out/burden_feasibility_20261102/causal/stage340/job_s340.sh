#!/bin/bash
# Stage 340 (rules: causal/stage340/NOTES.md), one CPU job, nothing trained. Always exits 0; the last line says how it ended.   bash .../stage340/job_s340.sh place|read
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni O=$D/adni/stage340 S=$D/stage340
stop() { echo "$(date '+%F %T') SPOT JOB FAILED: $*"; exit 0; }
check() { [ "$(sha256sum "$1" | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"; }
check $S/spot340.py SPOTSHA
check $D/stage330/window330.py 4ae52d88c660
export PYTHONPATH=$S:$D/stage330 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
[ "$1" = place ] && export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 || export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
mkdir -p "$O"; T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
echo "$(date '+%F %T') stage 340 $1 on $(hostname)"
if [ "$1" = place ]; then python $S/spot340.py place "$T/place.json" --adni $A --procs 16 > "$O/place.log" 2>&1
else python $S/spot340.py read "$T/read.json" --adni $A --place $O/place.json > "$O/read.log" 2>&1; fi || stop "$(tail -n 1 "$O/$1.log" | cut -c1-200)"
[ "$(cat "$T/$1.json" "$O/$1.log" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}')" = 0 ] || stop "the outputs hold a subject ID"
cp "$T/$1.json" "$O/$1.json"
echo "$(date '+%F %T') SPOT JOB DONE $1"
