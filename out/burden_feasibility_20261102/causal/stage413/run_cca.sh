#!/bin/bash
cd "$(dirname "$0")" || exit 1; A=$PWD; . ../stage418/m26/env26.sh; export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2; echo 600 > /proc/self/oom_score_adj
cd /home/ng24/projects/multiview-crl; for w in "$@"; do nice -n 19 $PY $A/cca34.py $w || exit 1; done; echo CCA ENDED
