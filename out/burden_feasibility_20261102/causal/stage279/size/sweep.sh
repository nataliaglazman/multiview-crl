#!/bin/bash
# Stage 279, sizing only (no training, no result of the stage's question): the image effect E of one own part under
# candidate settings, with stage 278's effect.py on 60 test subjects. One line per setting: NAME PART ARGS...
#   bash causal/stage279/size/sweep.sh < settings.txt
cd "$(dirname "$0")/../../../../.."
D=out/burden_feasibility_20261102
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while read -r name part rest; do
    [ -n "$name" ] || continue
    [ -s "$D/causal/stage279/size/$name.json" ] && { echo "$name: already measured"; continue; }
    taskset -c 1-6 /home/ng24/miniconda3/envs/monai_env/bin/python $D/causal/stage278/effect.py \
        "$D/causal/stage279/size/$name.json" --subjects 60 --workers 6 --parts $part $rest 2>&1 | grep -E "^$part|G2|rror"
done
