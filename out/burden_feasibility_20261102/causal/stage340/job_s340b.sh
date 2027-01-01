#!/bin/bash
# Stage 340, second and last check (rules: causal/stage340/NOTES.md), one CPU job, nothing trained. Always exits 0; the last line says how it ended.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni O=$D/adni/stage340 S=$D/stage340
stop() { echo "$(date '+%F %T') SPOT CHECK 2 FAILED: $*"; exit 0; }
check() { [ "$(sha256sum "$1" | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"; }
check $S/spot340.py SPOTSHA
check $S/again340.py AGAINSHA
check $D/stage330/window330.py 4ae52d88c660
export PYTHONPATH=$S:$D/stage330 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
echo "$(date '+%F %T') stage 340 second check on $(hostname)"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python $S/again340.py contrast "$T/again_place.json" --adni $A --place $O/place.json --procs 16 > "$O/again_place.log" 2>&1 || stop "$(tail -n 1 "$O/again_place.log" | cut -c1-200)"
OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 python $S/again340.py read "$T/again_read.json" --adni $A --place "$T/again_place.json" > "$O/again_read.log" 2>&1 || stop "$(tail -n 1 "$O/again_read.log" | cut -c1-200)"
[ "$(cat "$T"/*.json "$O"/again_*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}')" = 0 ] || stop "the outputs hold a subject ID"
cp "$T"/again_*.json "$O/"
echo "$(date '+%F %T') SPOT CHECK 2 DONE"
