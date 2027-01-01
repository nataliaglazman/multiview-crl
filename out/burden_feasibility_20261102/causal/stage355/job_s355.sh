#!/bin/bash
# Stage 355 (rules: causal/stage355/NOTES.md), part 1: one CPU job, nothing trained. Always exits 0 (a non-zero exit makes Run:ai start the pod again); the last line says how it ended.
# adni/stage355/draw holds numbers per person: it stays on the cluster. A part that is done is not repeated.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni O=$D/adni/stage355 S=$D/stage355
stop() { echo "$(date '+%F %T') CHECK FAILED: $*"; exit 0; }
check() { [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"; }
check $S/spots355.py c69f6529f12f
check $S/recount355.py af1191f1d474
check $D/stage343/spots343.py 88c5921f8e9f
check $D/stage340/spot340.py 3c23bb5a72d7
check $D/stage340/again340.py f8fbf1dfc454
check $D/stage330/window330.py 4ae52d88c660
check $A/stage340/place.json da16d7601f53
export PYTHONPATH=$S:$D/stage343:$D/stage340:$D/stage330 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$O/logs"
last() { tail -n 1 "$O/logs/$1.log" | cut -c1-200; }
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1; }
echo "$(date '+%F %T') START stage 355, the check, on $(hostname)"
threads 1
if ! grep -qx 'PLACE DONE' "$O/logs/place.log" 2> /dev/null; then
    python $S/spots355.py place "$O/place.json" --adni $A --small $A/stage340/place.json --procs 16 > "$O/logs/place.log" 2>&1 || stop "place: $(last place)"
fi
grep -q '^STOP' "$O/logs/place.log" && { echo "$(date '+%F %T') CHECK STOPPED: $(last place)"; exit 0; }
grep -qx 'PLACE DONE' "$O/logs/place.log" || stop "place: $(last place)"
echo "$(date '+%F %T') the places are drawn"
if ! grep -qx 'DRAW DONE' "$O/logs/draw.log" 2> /dev/null; then
    python $S/spots355.py draw "$O/draw" --adni $A --place "$O/place.json" --procs 16 > "$O/logs/draw.log" 2>&1 || stop "draw: $(last draw)"
fi
echo "$(date '+%F %T') the scalings are measured"
threads 16
python $S/spots355.py read "$O/read.json" --adni $A --place "$O/place.json" --draw "$O/draw" > "$O/logs/read.log" 2>&1 || stop "read: $(last read)"
echo "$(date '+%F %T') read: $(last read)"
threads 1
export OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
python $S/recount355.py "$O/place.json" "$O/read.json" "$O/draw" --adni $A --procs 16 > "$O/logs/recount.log" 2>&1 || stop "recount: $(last recount)"
[ "$(cat "$O"/*.json "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}')" = 0 ] || stop "an output holds a subject ID"
grep -qx 'RECOUNT AGREES' "$O/logs/recount.log" || stop "the second program disagrees"
grep -qx 'A GATE FAILS: NOTHING IS READ' "$O/logs/read.log" && stop "with nothing planted the reader finds the amount"
echo "$(date '+%F %T') CHECK DONE"
