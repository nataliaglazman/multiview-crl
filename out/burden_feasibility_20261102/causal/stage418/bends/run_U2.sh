#!/bin/bash
# parts U2 and U3: codes, one file, studies on the cluster, graphs here, results
cd "$(dirname "$0")" || exit 1; echo 700 > /proc/self/oom_score_adj; P=$PWD
wait_gb() { until [ "$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)" -ge "$1" ]; do sleep 10; done; }
(cd ../../.. && sha256sum -c --quiet causal/stage418/bends/frozen_U2.sha256) || exit 1
while pgrep -f "bends/export_U2.py$" > /dev/null; do sleep 5; done
[ -s U2_export.npz ] || { echo "NO EXPORT"; exit 1; }
until [ -s ../../stage413/codes/r34_autoencoder128_turnedup_look-alikes_6_course.npz ]; do sleep 10; done; sleep 10; wait_gb 11; [ -s U2_export2.npz ] || exit 1
wait_gb 14; export OMP_NUM_THREADS=2; bash ../m26/py26.sh $P/study_U2.py pack $P/U2_pack1.npz || exit 1
echo "$(date -u +%T) PACKED"
bash go_study2.sh U2_pack1.npz 1 6 > go_study2_1.log 2>&1 &
wait_gb 12; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 5 bash ../m26/py26.sh $P/study_U2.py graph $P/U2_pack1.npz $P/U2_graph1.json 4 || echo "NO GRAPHS"
echo "$(date -u +%T) GRAPHS"
wait
bash ../m26/py26.sh $P/result_U2.py U2 > /dev/null && bash ../m26/py26.sh $P/result_U2.py U3 > /dev/null && echo "$(date -u +%T) U2U3 DONE"
