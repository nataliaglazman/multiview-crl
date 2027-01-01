#!/bin/bash
# Stage 327: every test on the files as they are, side by side, on the CPU. When all pass, checks.txt gets a line naming each
# file submit327.sh sends, with its checksum; submit327.sh sends nothing else.
#   CLUSTER_ADNI_WIDTH=the cluster's stage90/adni_width.py bash check327.sh STAGE_319_CHECKS WORK_FOLDER
# STAGE_319_CHECKS: the folder check319.sh worked in (its made-up scans in standin/, its small trained networks in mock/).
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) T=$(realpath "$1") W=$2
PY="/home/ng24/miniconda3/envs/monai_env/bin/python -W ignore"
cd "$S/../../../.." || exit 1
mkdir -p "$W"
# The PC has no swap and is shared: start only with 12 GB free, and let the system stop these tests first if memory runs out.
free=$(awk '/^MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
[ "$free" -ge 12 ] || { echo "NOT RUN: only $free GB of memory free"; exit 1; }
echo 900 > /proc/self/oom_score_adj
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 THREADS=1
S319_STANDIN=$T/standin S319_RUNS=$T/mock/a/adni $PY "$S/test_codes327.py" > "$W/codes.txt" 2>&1 & a=$!
$PY "$S/test_score327.py" > "$W/score.txt" 2>&1 & b=$!
$PY "$S/test_rules327.py" > "$W/rules.txt" 2>&1 & c=$!
bash "$S/mock327.sh" "$T/mock/a/adni/runs" "$W/mock" > "$W/mock.txt" 2>&1 & d=$!
wait $a; ra=$?; wait $b; rb=$?; wait $c; rc=$?; wait $d
for f in codes score rules; do echo "$f: $(grep -E '^(Ran|OK|FAILED)' "$W/$f.txt" | tr '\n' ' ')"; done; tail -n 22 "$W/mock.txt"
if [ $ra = 0 ] && [ $rb = 0 ] && [ $rc = 0 ] && grep -qx 'MOCK 327 PASSES' "$W/mock.txt"; then
    line="CHECKED"
    for f in codes327.py score327.py rates.csv job327.sh; do line="$line $f $(sha256sum "$S/$f" | cut -c1-12)"; done
    echo "$line" >> "$S/checks.txt"
    echo "all tests pass; checks.txt has the line for these files"
else
    echo "NOT RECORDED: a test failed"; exit 1
fi
