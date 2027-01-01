#!/bin/bash
# second round, 512 numbers, and both scans side by side
cd "$(dirname "$0")" || exit 1
export OMP_NUM_THREADS=4
bash ../m26/py26.sh $PWD/export_U2c.py 2 drawn7 small7 strong512:24000 > pack2.log 2>&1; grep -q "PACK DONE" pack2.log || { echo "PACK 2 FAILED"; tail -3 pack2.log; exit 1; }
echo "$(date -u +%T) pack 2"
setsid nohup bash go_study2.sh U2_pack2.npz 2 2 > go_2.log 2>&1 < /dev/null &
(bash ../m26/py26.sh $PWD/study_U2.py graph U2_pack2_plain.npz U2_graph2.json 5 > graph2.log 2>&1; echo "$(date -u +%T) graphs 2 ended") &
bash ../m26/py26.sh $PWD/both_U4.py pack U2_packB1.npz "alike 6" "alike 7" "alike 8" "contrastive128 6" "contrastive128 7" "contrastive128 8" "strong 6" "auto alike 6" "auto random 6" "auto128 alike 6" "auto128 alike 7" "loudest 512 up" "loudest 128 up" "match 512" "match 128" > packB1.log 2>&1; grep -q PACKED packB1.log || { echo "PACK B1 FAILED"; tail -3 packB1.log; exit 1; }
echo "$(date -u +%T) pack B1"
bash go_study2.sh U2_packB1.npz B1 2 > go_B1.log 2>&1
while ! grep -qE "STUDIES BACK|not copied|exists|changed|answer" go_2.log; do sleep 10; done
wait; echo "$(date -u +%T) ROUND2 ENDED"
