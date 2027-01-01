#!/bin/bash
# Stage 319: every test on the files as they are, side by side, on the CPU. When all pass, checks.txt gets a line naming
# each file submit319.sh sends, with its checksum; submit319.sh sends nothing else.
#   CLUSTER_ADNI_WIDTH=the cluster's stage90/adni_width.py bash check319.sh WORK_FOLDER
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=$1
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
cd "$S/../../../.." || exit 1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
mkdir -p "$W"
[ -d "$W/standin" ] || $PY "$S/standin319.py" "$W/standin" || exit 1
S319_STANDIN=$W/standin OMP_NUM_THREADS=1 PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    $PY "$S/test_pair319.py" > "$W/pair.txt" 2>&1 & a=$!
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PY "$S/test_score319.py" > "$W/score.txt" 2>&1 & b=$!
bash "$S/mock319.sh" "$W/standin" "$W/mock" > "$W/mock.txt" 2>&1 & c=$!
THREADS=3 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 $PY "$S/test_reader319.py" > "$W/reader.txt" 2>&1 & e=$!
wait $a; ra=$?; wait $b; rb=$?; wait $c; wait $e; re=$?
tail -n 3 "$W/pair.txt" | tr '\n' ' '; echo; tail -n 3 "$W/score.txt" | tr '\n' ' '; echo; tail -n 5 "$W/reader.txt" | tr '\n' ' '; echo; tail -n 14 "$W/mock.txt"
if [ $ra = 0 ] && [ $rb = 0 ] && [ $re = 0 ] && grep -qx 'MOCK 319 PASSES' "$W/mock.txt"; then
    line="CHECKED"
    for f in pair319.py curve319.py score319.py job_train.sh job_score.sh; do line="$line $f $(sha256sum "$S/$f" | cut -c1-12)"; done
    echo "$line" >> "$S/checks.txt"
    echo "all tests pass; checks.txt has the line for these files"
else
    echo "NOT RECORDED: a test failed"; exit 1
fi
