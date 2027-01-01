#!/bin/bash
# after the two networks with 512 numbers: read all kinds, choose the batches by rule 9, train the autoencoder with 128 numbers, read again
cd "$(dirname "$0")" || exit 1; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
L=../../logs/ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
look() { until [ "$(free_gb)" -ge 12 ] && ! pgrep -f "^[^ ]*python [^ ]*score34.py" > /dev/null; do sleep 10; done
  sha256sum -c --quiet frozen_score34.sha256 && bash ../stage418/m26/py26.sh $PWD/score34.py codes && bash ../stage418/m26/py26.sh $PWD/score34.py read || { echo "STOPPED: score34"; exit 1; }; cp read34.txt "$1"; echo "$(date -u +%T) $1"; }
until tail -c 20 ${L}_quiet398_rebuild413_nb1999_codebatch_predict0_c512_20k_s6.log | grep -q DONE; do sleep 10; done
look read34_random.txt > next34_1.log 2>&1
kind=$(grep -o "(rule 9): [a-z-]*" read34.txt | cut -d' ' -f3)
case $kind in random) b=random ;; look-alikes) b=alike ;; *) echo "no choice by rule 9"; exit 1 ;; esac
until [ "$(free_gb)" -ge 14 ]; do sleep 10; done
echo "$(date -u '+%F %T') GMT autoencoder turned 128 6 $b: memory free $(free_gb) GB" | tee -a queue34.log
YES34="$YES34" bash run34.sh autoencoder turned 128 6 $b >> train34.log 2>&1 < /dev/null
until tail -c 20 ${L}_rebuild413_nb31_codebatch_predict0_c512_20k_s6.log | grep -q DONE; do sleep 10; done
look read34_seed6.txt > next34_2.log 2>&1; echo "ALL OF SEED 6 READ $(date -u +%T)"
