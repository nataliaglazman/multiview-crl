#!/bin/bash
# when a stronger run has ended: read all its good steps; when both and copies 7, 8 are there: the second round of U2/U3
cd "$(dirname "$0")" || exit 1; echo 600 > /proc/self/oom_score_adj; B=$PWD/../stage418/bends
wait_gb() { until [ "$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)" -ge "$1" ]; do sleep 10; done; }
gone() { ! pgrep -f "^bash run34r.sh $1" > /dev/null; }
until gone 512 && gone 128; do sleep 15; done; export OMP_NUM_THREADS=2
wait_gb 12; bash ../stage418/m26/py26.sh $PWD/strong34r.py codes && bash ../stage418/m26/py26.sh $PWD/strong34r.py read; echo "$(date -u +%T) STRONG READ"
H=../../logs/ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a
until [ "$(for f in ${H}_quiet398_rebuild413_nb31_codebatch_predict0_c128_20k_s8.log ${H}_rebuild413_nb31_codebatch_predict0_c512_20k_s8.log; do tail -c 30 $f; done | grep -c DONE)" = 2 ]; do sleep 15; done; sleep 20
wait_gb 12; bash ../stage418/m26/py26.sh $B/export_U2c.py || exit 1
(cd $B && bash go_study2.sh U2_pack2.npz 2 3 > go_study2_2.log 2>&1) &
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; wait_gb 12
nice -n 5 bash ../stage418/m26/py26.sh $B/study_U2.py graph $B/U2_pack2_plain.npz $B/U2_graph2.json 5; wait
bash ../stage418/m26/py26.sh $B/result_U2.py U3 > /dev/null; bash ../stage418/m26/py26.sh $B/table_U2.py > /dev/null; echo "$(date -u +%T) ROUND 2 DONE"
