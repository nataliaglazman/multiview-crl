#!/bin/bash
# Stage 345 (rules: causal/stage345/NOTES.md), one CPU job before the training: region g02's cut scans with the 4 spots drawn in, and the gates on them.
# Always exits 0 (a non-zero exit makes Run:ai start the pod again without a word); the last line says how it ended.
#   bash out/burden_feasibility_20261102/stage345/job_plant345.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni O=$D/adni/stage345 S=$D/stage345
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
check() { [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"; }
check $S/spots345.py 224751617e1e
check $D/stage343/spots343.py 88c5921f8e9f
check $D/stage340/spot340.py 3c23bb5a72d7
check $D/stage340/again340.py f8fbf1dfc454
check $D/stage330/window330.py 4ae52d88c660
check $A/stage343/place.json 011c61a50454
[ -e "$O/DONE_plant" ] && { echo "$(date '+%F %T') JOB DONE plant (before this start)"; exit 0; }
echo "$(date '+%F %T') START stage 345, the spots, on $(hostname)"
mkdir -p "$O/logs"
PYTHONPATH=$S:$D/stage343:$D/stage340:$D/stage330 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 \
    python $S/spots345.py plant "$O/plant.json" --adni $A --place $A/stage343/place.json --reads $A/stage343/read.json > "$O/logs/plant.log" 2>&1 || stop "$(tail -n 1 "$O/logs/plant.log" | cut -c1-200)"
grep -qx 'PLANT DONE' "$O/logs/plant.log" || stop "the planting did not finish"
[ "$(cat "$O/plant.json" "$O/logs/plant.log" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}')" = 0 ] || stop "the output holds a subject ID"
grep '^READER' "$O/logs/plant.log"
touch "$O/DONE_plant"
echo "$(date '+%F %T') JOB DONE plant"
