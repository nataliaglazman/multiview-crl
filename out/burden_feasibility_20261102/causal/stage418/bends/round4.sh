#!/bin/bash
cd "$(dirname "$0")" || exit 1; B=$PWD
export OMP_NUM_THREADS=3 TMPDIR=/data/natalia/stage413_fresh/tmp
bash ../m26/py26.sh $B/export_U2d.py 4 s7:16000 crossed:28000 > pack4.log 2>&1; grep -q "PACK DONE" pack4.log || { echo "PACK 4 FAILED"; tail -3 pack4.log; exit 1; }
echo "$(date -u +%T) pack 4"
(bash go_study2.sh U2_pack4.npz 4 2 > go_4.log 2>&1; echo "$(date -u +%T) go 4: $(tail -n 1 go_4.log)") &
OMP_NUM_THREADS=1 bash ../m26/py26.sh $B/study_U2.py graph $B/U2_pack4_plain.npz $B/U2_graph4.json 4 > graph4.log 2>&1
bash ../m26/py26.sh $B/both_U4.py pack $B/U2_packB4.npz "strong128 7" "strong128 crossed 6" > packB4.log 2>&1; grep -q PACKED packB4.log || { echo "PACK B4 FAILED"; tail -3 packB4.log; exit 1; }
echo "$(date -u +%T) pack B4"
bash go_study2.sh U2_packB4.npz b4 1 > go_b4.log 2>&1; echo "$(date -u +%T) go b4: $(tail -n 1 go_b4.log)"
wait; echo ROUND4 ENDED
