#!/bin/bash
# Stage 252's stand-in tests on the PC, one part after another (no ADNI data, no downloaded weights). Writes its PID to
# test.pid and each part's lines to test_<part>.log (a new file each time, so a stopped run cannot write into it).
#   bash run_test252.sh OUT_DIR [PART ...]     (a new folder, about 1.5 GB, removed as each part ends; default: all three)
cd "$(dirname "$0")/../../../.."
S=out/burden_feasibility_20261102/causal/stage252
OUT=$1; shift
echo $$ > "$S/test.pid"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
for part in ${*:-basics plain planted}; do
    rm -f "$S/test_$part.log"
    /home/ng24/miniconda3/envs/monai_env/bin/python "$S/test_score252.py" "$part" "$OUT/$part" 2>&1 \
        | grep --line-buffered -v "skip connect id" > "$S/test_$part.log"
done
