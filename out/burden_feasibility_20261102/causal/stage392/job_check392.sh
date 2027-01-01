#!/bin/bash
# Stage 392, first job, one CPU job (rules: causal/stage392/NOTES.md): the leftovers of the 16 regions (96 files, about 40 GB, one row a person, they stay in adni/stage392/boxes) and the checks before
# training. Written by make_jobs392.py. Always exits 0; the last line says how it ended, TRAIN or STOP. A pod that is started again keeps the regions that are done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni O=$D/adni/stage392 H=$D/stage392
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
for pair in $H/peel392.py:88d48bcb2ac2 $H/rules_frozen.md:dba0456fdbda $D/stage330/window330.py:4ae52d88c660 $D/stage330/maps330.npz:2b634e72aabc $A/stage330/joined/F16_s42.npz:8e14e1679c13; do
    [ "$(sha256sum "${pair%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%:*} is not ${pair##*:}"
done
[ -e "$A/stage330/DONE_cut" ] || stop "stage 330's regions are not there"
[ -e "$O/DONE_check" ] && { echo "$(date '+%F %T') JOB DONE check: $(cat "$O/DONE_check")"; exit 0; }
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$O/logs" || stop "no folder"
echo "$(date '+%F %T') START stage 392 check on $(hostname)"
python "$H/peel392.py" leftovers "$A" "$O" --jobs 4 >> "$O/logs/leftovers.log" 2>&1 || stop "leftovers: $(tail -n 1 "$O/logs/leftovers.log" | cut -c1-200)"
word=$(sed -n 's/^CHECK 392: //p' "$O/logs/leftovers.log" | tail -n 1 | cut -d, -f1); case "$word" in TRAIN | STOP) ;; *) stop "no word" ;; esac
[ "$word" = STOP ] || [ "$(ls "$O"/boxes/*.npy | wc -l)" = 96 ] || stop "not 96 files"
n=$(cat "$O"/check.json "$O"/regions/*.json "$O/logs/leftovers.log" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true); [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
echo "$word" > "$O/DONE_check"
echo "$(date '+%F %T') JOB DONE check: $word"
