#!/bin/bash
# Stage 343 (rules: causal/stage343/NOTES.md), one CPU job, nothing trained. Always exits 0; the last line says how it ended.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni O=$D/adni/stage343 S=$D/stage343
stop() { echo "$(date '+%F %T') SPOTS FAILED: $*"; exit 0; }
check() { [ "$(sha256sum "$1" | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"; }
check $S/spots343.py 88c5921f8e9f
check $S/recount343.py 53a01eb6ffb7
check $D/stage340/spot340.py 3c23bb5a72d7
check $D/stage340/again340.py f8fbf1dfc454
check $D/stage330/window330.py 4ae52d88c660
check $A/stage340/place.json da16d7601f53
export PYTHONPATH=$S:$D/stage340:$D/stage330 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$O"; T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
last() { tail -n 1 "$O/$1.log" | cut -c1-200; }
echo "$(date '+%F %T') stage 343 on $(hostname)"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python $S/spots343.py place "$T/place.json" --adni $A --lesions $A/stage340/place.json --procs 16 > "$O/place.log" 2>&1 || stop "$(last place)"
OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 python $S/spots343.py read "$T/read.json" --adni $A --place "$T/place.json" > "$O/read.log" 2>&1 || stop "$(last read)"
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python $S/recount343.py "$T/place.json" "$T/read.json" --adni $A --procs 8 > "$O/recount.log" 2>&1 || stop "$(last recount)"
[ "$(cat "$T"/*.json "$O"/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}')" = 0 ] || stop "the outputs hold a subject ID"
cp "$T/place.json" "$T/read.json" "$O/"
echo "$(date '+%F %T') SPOTS DONE"
