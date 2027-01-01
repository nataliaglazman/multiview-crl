#!/bin/bash
# Three networks side by side, 2 threads each, low priority; waits for 13 GB free before each.
cd /home/ng24/projects/multiview-crl || exit 1
T=$PWD/out/burden_feasibility_20261102/causal/stage385/oneside; O=$T/out; mkdir -p $O
(cd $T && sha256sum -c --quiet frozen.sha256) || { echo "STOPPED: a frozen file changed"; exit 1; }
echo 600 > /proc/self/oom_score_adj; renice -n 10 $$ > /dev/null
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 KMP_BLOCKTIME=0 OMP_WAIT_POLICY=PASSIVE PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
[ -s $O/draws.npz ] || $PY $T/oneside385.py draws $O || { echo "STOPPED: draws"; exit 1; }
one() { for s in 66 67 68 69 70; do
    for ((i = 0; i < 240; i++)); do free=$(awk "/MemAvailable/ {print int(\$2 / 1048576)}" /proc/meminfo); [ "$free" -ge 13 ] && break; sleep 15; done; [ "$free" -ge 13 ] || { echo "STOPPED: $free GB free"; return 1; }
    $PY $T/oneside385.py read $O $1 $s || { echo "$(date +%T) STOPPED: $1 $s"; return 1; }; done; }
p=(); for k in contrastive autoencoder untrained; do one $k & p+=($!); sleep 45; done
bad=0; for q in "${p[@]}"; do wait $q || bad=1; done; [ $bad = 0 ] || exit 1
$PY $T/oneside385.py result $O > /dev/null && echo "$(date +%T) RESULT DONE"
