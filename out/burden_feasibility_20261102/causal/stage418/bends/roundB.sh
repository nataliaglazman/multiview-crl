#!/bin/bash
cd "$(dirname "$0")" || exit 1
export OMP_NUM_THREADS=4 TMPDIR=/data/natalia/stage413_fresh/tmp
bash ../m26/py26.sh $PWD/both_U4.py pack $PWD/U2_packB1.npz "alike 6" "alike 7" "alike 8" "contrastive128 6" "contrastive128 7" "contrastive128 8" "strong 6" "auto alike 6" "auto random 6" "auto128 alike 6" "auto128 alike 7" "loudest 512 up" "loudest 128 up" "match 512" "match 128" > packB1.log 2>&1; grep -q PACKED packB1.log || { echo "PACK B1 FAILED"; tail -3 packB1.log; exit 1; }
echo "$(date -u +%T) pack B1"
bash go_study2.sh U2_packB1.npz B1 2 > go_B1.log 2>&1; tail -1 go_B1.log
