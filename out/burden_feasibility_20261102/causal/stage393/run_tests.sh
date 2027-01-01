#!/bin/bash
# Stage 393's quick tests on made-up arrays (CPU).   bash run_tests.sh WORK
S=$(cd "$(dirname "$0")" && pwd) W=$(realpath "$1"); cd "$S/../../../.." || exit 1
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore PY=/home/ng24/miniconda3/envs/monai_env/bin/python
d=out/burden_feasibility_20261102 c=$d/causal; SHIM=out/regional_pilot_20261028/shim:. K=$c/stage371/cluster_code/stage90
p=$S; for s in 330 317 305 281 260 222 251 187 288; do p=$p:$c/stage$s; done
PYTHONPATH=$p:$K:$d:$SHIM $PY "$S/test_score_pilot.py" "$W" > "$S/test_score_pilot.txt" 2>&1; grep "^ok\|TESTS PASS\|Error\|^PILOT" "$S/test_score_pilot.txt"
p=$S; for s in 323 318 305 304/quick 281 260 251 187 208; do p=$p:$c/stage$s; done
PYTHONPATH=$p:$K:$d:$SHIM $PY "$S/test_beside.py" > "$S/test_beside.txt" 2>&1; tail -n 1 "$S/test_beside.txt"
PYTHONPATH=$K:$d:$SHIM $PY "$S/test_sides.py" "$W" > "$S/test_sides.txt" 2>&1; cat "$S/test_sides.txt"
