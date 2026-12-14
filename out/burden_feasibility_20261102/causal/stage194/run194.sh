#!/bin/bash
# Stage 194 on the PC (rules in causal/stage194/NOTES.md, written 12 Dec 22:11): build the seven synthetic banks one
# at a time (build194.py, 8 workers each), then score them (score194.py) and write the rules. No ADNI data; the banks
# go in this session's scratchpad and are temporary (they rebuild exactly from the code).
#   bash run194.sh BANKS_DIR
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd)
B=$1
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
export OMP_NUM_THREADS=1 BANK_WORKERS=8
grep -q "TEST SCORE194 PASSES" "$S/test_score194.log" || { echo "test_score194.py has not passed"; exit 1; }
echo "$(date '+%F %T') stage 194 on $(hostname)"
declare -A ARGS=([s0]="--amp 1 --nuisance 0" [s1]="--amp 0.03125 --nuisance 0" [s2]="--amp 1 --nuisance 1"
                 [s3]="--amp 0.03125 --nuisance 1" [a4]="--amp 0.25 --nuisance 0" [a16]="--amp 0.0625 --nuisance 0"
                 [k3]="--amp 1 --nuisance 3")
mkdir -p "$B"
for arm in s0 s1 s2 s3 a4 a16 k3; do
    if [ -f "$B/$arm/bank194.json" ]; then echo "$arm already built"; continue; fi
    # shellcheck disable=SC2086
    $PY "$S/build194.py" "$B/$arm" ${ARGS[$arm]} 2> "$B/$arm.build.err" | tail -1
    echo "$(date '+%F %T') built $arm"
done
$PY "$S/score194.py" "$S/score.json" --banks "$B" --jobs 8
$PY "$S/score194.py" rules "$S/score.json" --summary "$S/rules.txt" > /dev/null
echo "$(date '+%F %T') stage 194 DONE"
