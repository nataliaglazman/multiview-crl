#!/bin/bash
# arm A ended -> codes -> reading
cd "$(dirname "$0")/../stage418" || exit 1
L=../../logs/ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_quiet398_alike413_nb31_codebatch_predict0_c512_20k_s6.log
until tail -c 50 $L | grep -q DONE; do pgrep -f "alike413_nb31_codebatch_predict0_c512_20k_s6" >/dev/null || { sleep 5; tail -c 50 $L | grep -q DONE || { echo "ENDED WITHOUT DONE"; exit 1; }; }; sleep 5; done
bash m26/py26.sh $PWD/../stage413/score30.py codes || exit 1
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 bash m26/py26.sh $PWD/../stage413/score30.py read
