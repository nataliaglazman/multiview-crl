#!/bin/bash
# 11:12: first start stopped before any reading (two import folders missing in inside385.py); frozen_first.sha256 holds the first version
# One network at a time, 8 threads, low priority. Stops if under 10 GB of memory are free.
cd /home/ng24/projects/multiview-crl || exit 1
T=out/burden_feasibility_20261102/causal/stage385/inside; O=$T/out; mkdir -p $O
echo 600 > /proc/self/oom_score_adj; renice -n 10 $$ > /dev/null
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 KMP_BLOCKTIME=0 OMP_WAIT_POLICY=PASSIVE PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
(cd $T && sha256sum -c --quiet frozen.sha256) || { echo "STOPPED: a frozen file changed"; exit 1; }
for part in first last; do for s in 66 67 68 69 70; do for k in contrastive autoencoder untrained; do
    f=$O/${k}_s$s.npz; [ $part = last ] && f=$O/${k}_s${s}_last.npz; [ -s $f ] && continue
    for ((i = 0; i < 240; i++)); do free=$(awk "/MemAvailable/ {print int(\$2 / 1048576)}" /proc/meminfo); [ "$free" -ge 10 ] && break; sleep 15; done; [ "$free" -ge 10 ] || { echo "$(date +%T) STOPPED: $free GB free for an hour"; exit 1; }
    $PY $T/inside385.py read $O $k $s $part || { echo "$(date +%T) STOPPED: $k $s failed"; exit 1; }
done; done
$PY $T/inside385.py result $O > /dev/null && echo "$(date +%T) RESULT DONE, $part" || echo "$(date +%T) STOPPED: result failed"; done
