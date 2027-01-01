#!/bin/bash
cd "$(dirname "$0")" || exit 1; echo 700 > /proc/self/oom_score_adj; P=$PWD
wait_gb() { until [ "$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)" -ge "$1" ]; do sleep 10; done; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ ! -s U2_pack1_plain.npz ]; then wait_gb 14; bash ../m26/py26.sh $P/plain_U2.py || exit 1; fi
wait_gb 12; nice -n 5 bash ../m26/py26.sh $P/study_U2.py graph $P/U2_pack1_plain.npz $P/U2_graph1.json 5 || exit 1
echo "$(date -u +%T) GRAPHS"
until grep -q "STUDIES BACK" go_study2_1.log; do sleep 15; done
bash ../m26/py26.sh $P/result_U2.py U2 > /dev/null && bash ../m26/py26.sh $P/result_U2.py U3 > /dev/null && echo "$(date -u +%T) U2U3 DONE"
