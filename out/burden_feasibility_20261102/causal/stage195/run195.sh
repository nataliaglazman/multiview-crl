#!/bin/bash
# Stage 195 on the PC (rules in causal/stage195/NOTES.md, written 13 Dec 00:11): the template from S0's training
# scans, every arm's stretch maps (S0 and S1 first), then the scorer and the rules. No ADNI data; the maps go in this
# session's scratchpad.
#   bash run195.sh BANKS_DIR WORK_DIR        (BANKS_DIR: stage 194's banks, DIR/s0 ...)
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd)
B=$1
W=$2
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
export OMP_NUM_THREADS=1
grep -q "TEST STRETCH195 PASSES" "$S/test_stretch195.log" || { echo "test_stretch195.py has not passed"; exit 1; }
echo "$(date '+%F %T') stage 195 on $(hostname)"
mkdir -p "$W"
if [ ! -f "$W/template/template.json" ]; then
    $PY "$S/stretch195.py" template "$B/s0" "$W/template" --workers 16 | grep -v '^{'
    echo "$(date '+%F %T') template built"
fi
for arm in s0 s1 a16 a4 s3; do
    if [ -f "$W/maps/$arm/stretch195.json" ]; then echo "$arm already registered"; continue; fi
    $PY "$S/stretch195.py" register "$B/$arm" "$W/template" "$W/maps/$arm" --workers 16 | grep -v '^{'
    echo "$(date '+%F %T') registered $arm"
done
$PY "$S/score195.py" "$S/score.json" --maps "$W/maps" --jobs 8
$PY "$S/score195.py" rules "$S/score.json" --summary "$S/rules.txt" > /dev/null
echo "$(date '+%F %T') stage 195 DONE"
