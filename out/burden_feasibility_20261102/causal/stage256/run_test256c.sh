#!/bin/bash
# The width control's stand-in tests on the PC (no ADNI data). Each part's lines go to a new test_c_<part>.log, which
# submit_s256c.sh reads; a part that is run again writes to a fresh file, so a stopped run cannot write into it.
#   bash run_test256c.sh OUT_DIR PART       (PART: basics or end; OUT_DIR/PART must not exist, about 1 GB, removed at the end)
cd "$(dirname "$0")/../../../.."
S=out/burden_feasibility_20261102/causal/stage256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export JOBS=${JOBS:-8}
rm -f "$S/test_c_$2.log"
/home/ng24/miniconda3/envs/monai_env/bin/python "$S/test_width256.py" "$2" "$1/$2" 2>&1 \
    | grep --line-buffered -v "skip connect id" > "$S/test_c_$2.log"
