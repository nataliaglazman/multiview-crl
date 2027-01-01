#!/bin/bash
# Same program and rules as run.sh; the first part with three networks side by side (one kind each), 2 threads each; then run.sh for the result and the last map.
cd /home/ng24/projects/multiview-crl || exit 1
T=out/burden_feasibility_20261102/causal/stage385/inside; O=$T/out
echo 600 > /proc/self/oom_score_adj; renice -n 10 $$ > /dev/null
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 KMP_BLOCKTIME=0 OMP_WAIT_POLICY=PASSIVE PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
(cd $T && sha256sum -c --quiet frozen.sha256) || { echo "STOPPED: a frozen file changed"; exit 1; }
one() {
    for s in 66 67 68 69 70; do [ -s $O/${1}_s$s.npz ] && continue
        for ((i = 0; i < 240; i++)); do free=$(awk "/MemAvailable/ {print int(\$2 / 1048576)}" /proc/meminfo); [ "$free" -ge 10 ] && break; sleep 15; done; [ "$free" -ge 10 ] || { echo "$(date +%T) STOPPED: $free GB free for an hour"; return 1; }
        $PY $T/inside385.py read $O $1 $s first || { echo "$(date +%T) STOPPED: $1 $s failed"; return 1; }
    done
}
p=(); for k in contrastive autoencoder untrained; do one $k & p+=($!); sleep 40; done
bad=0; for q in "${p[@]}"; do wait $q || bad=1; done; [ $bad = 0 ] || { echo "STOPPED: a worker failed"; exit 1; }
exec bash $T/run.sh
