#!/bin/bash
# Stage 369, check 6: the whole program and the second count on three made-up worlds with a known answer (two splits instead of ten, all else as in the job).   bash trial369.sh WORK > trial.txt
set -uo pipefail
cd "$(dirname "$0")" || exit 1
P=${PY:-python} W=$1 bad=0
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
echo "hip369.py $(sha256sum hip369.py | cut -c1-12) count369.py $(sha256sum count369.py | cut -c1-12)"
for c in even shared notspecial; do
    w=$W/full_$c; [ ! -e "$w" ] || { echo "$w exists"; exit 1; }
    mkdir -p "$w"
    $P hip369.py mock "$w" --case $c > "$w/log" 2>&1 && $P hip369.py run "$w" "$w/result.json" --jobs "${JOBS:-12}" --splits 2 >> "$w/log" 2>&1 && $P hip369.py rule "$w/result.json" --out "$w/rule.txt" >> "$w/log" 2>&1 \
        && $P count369.py "$w" "$w/result.json" --jobs "${JOBS:-12}" --out "$w/count.txt" >> "$w/log" 2>&1 || { echo "WORLD $c: the program stopped: $(tail -n 1 "$w/log")"; bad=1; continue; }
    $P test369.py answer $c "$w/result.json" "$w/count.txt" | tee "$w/answer"
    grep -q RIGHT "$w/answer" || bad=1
done
[ $bad = 0 ] && echo "TRIAL PASSES" || echo "TRIAL FAILS"
