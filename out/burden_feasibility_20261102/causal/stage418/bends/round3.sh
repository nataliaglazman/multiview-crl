#!/bin/bash
# second round, 128 numbers; both scans for the last two
cd "$(dirname "$0")" || exit 1; B=$PWD
export OMP_NUM_THREADS=3 TMPDIR=/data/natalia/stage413_fresh/tmp
bash ../m26/py26.sh $B/export_U2c.py 3 small8 strong128:26000 > pack3.log 2>&1; grep -q "PACK DONE" pack3.log || { echo "PACK 3 FAILED"; tail -3 pack3.log; exit 1; }
echo "$(date -u +%T) pack 3"
(bash go_study2.sh U2_pack3.npz 3 1 > go_3.log 2>&1; echo "$(date -u +%T) go 3: $(tail -1 go_3.log)") &
OMP_NUM_THREADS=1 bash ../m26/py26.sh $B/study_U2.py graph $B/U2_pack3_plain.npz $B/U2_graph3.json 4 > graph3.log 2>&1
until grep -q "pack B1\|FAILED" roundB.log; do sleep 5; done
bash ../m26/py26.sh $B/both_U4.py pack $B/U2_packB3.npz "strong128 6" "auto128 alike 8" > packB3.log 2>&1; grep -q PACKED packB3.log || { echo "PACK B3 FAILED"; tail -3 packB3.log; exit 1; }
echo "$(date -u +%T) pack B3"
bash go_study2.sh U2_packB3.npz B3 1 > go_B3.log 2>&1; echo "$(date -u +%T) go B3: $(tail -1 go_B3.log)"
wait; echo ROUND3 ENDED
