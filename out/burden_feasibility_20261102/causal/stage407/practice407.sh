#!/bin/bash
. "$(dirname "$0")/env407.sh"; export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5
P=$D/runs/ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c10_20k_a100; R="${P}_s36 ${P}_s37 ${P}_s38"; set -e
date; $PY $S/check407.py codes $S/practice --bank $BANK --device cpu --batch 16 $R
date; $PY $S/safeguard407.py $R
date; $PY $S/check407.py predict $S/practice; $PY $S/check407.py read $S/practice --bank $BANK; date; echo PRACTICE DONE
