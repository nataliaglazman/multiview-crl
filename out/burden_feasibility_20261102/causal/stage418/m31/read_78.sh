#!/bin/bash
# waits for a copy to end, then its codes (card) and its reading, one thread a worker
cd "$(dirname "$0")"; echo 700 > /proc/self/oom_score_adj; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum -c frozen_31b_seeds.sha256 || exit 1
for s in 7 8; do L=../../../logs/ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_still31_secondown418_nb1999_codebatch_predict0_c512_20k_s$s.log
until tail -c 20 $L | grep -q DONE; do sleep 5; done
until [ "$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)" -ge 8 ]; do sleep 5; done
bash ../m26/py26.sh $PWD/score31b.py codes $s && bash ../m26/py26.sh $PWD/score31b.py read $s; done; echo "COPIES READ"
