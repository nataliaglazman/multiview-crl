#!/bin/bash
# waits for look-alike copy $1 to end, then makes its codes and reads all copies there are; one processor thread a worker
cd "$(dirname "$0")"; echo 600 > /proc/self/oom_score_adj
L=../../logs/ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_quiet398_alike413_nb31_codebatch_predict0_c512_20k_s$1.log
until tail -c 20 $L | grep -q DONE; do sleep 5; done
until [ "$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)" -ge 6 ]; do sleep 5; done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
bash ../stage418/m26/py26.sh $PWD/score30.py codes && bash ../stage418/m26/py26.sh $PWD/score30.py read && echo "READ ENDED"
bash ../stage418/m26/py26.sh $PWD/../stage418/bends/sim_alike.py 2 $1 && echo "ALIKE ENDED"
