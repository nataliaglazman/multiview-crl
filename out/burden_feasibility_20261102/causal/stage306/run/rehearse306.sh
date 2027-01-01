#!/bin/bash
# Stage 306: a rehearsal of job306.sh on the PC's CPU, in a stand-in checkout under /tmp with the cluster's file versions and a small cut of the real bank
# (two seeds, 40 steps, batch 2): starts, is killed as Run:ai would kill it, starts again with the same command, and must end DONE with every code written.
set -uo pipefail
X=/home/ng24/projects/multiview-crl; T=/tmp/s306_test; R=$T/repo; D=out/burden_feasibility_20261102; S=$X/$D/causal/stage306
export PATH=$HOME/miniconda3/envs/monai_env/bin:$PATH CUDA_VISIBLE_DEVICES=
case $1 in
make)
    mkdir -p $R/$D/stage306 $R/$D/stage123 $R/$D/stage301
    for f in $X/*; do [ "$(basename $f)" = out ] || ln -sfn $f $R/; done; ln -sfn $X/out/regional_pilot_20261028 $R/out/
    cp $S/run/train306.py $S/run/job306.sh $R/$D/stage306/; cp $X/$D/causal/stage123/ae_bank.py $R/$D/stage123/; cp $X/$D/causal/stage301/{run_resumable.sh,resume301.py} $R/$D/stage301/
    ln -sfn $X/$D/reference $R/$D/reference
    cp $T/cluster_py/*.py $R/$D/  # the cluster's own scripts, all of them
    ln -sfn $T/bank $R/$D/bank_causal_nofield_fixedpos
    python - $X/$D/bank_causal_nofield_fixedpos $T/bank <<'PY'
import sys, numpy as np
a, b = sys.argv[1:]
for k in ("t1_04", "flair", "t1_04_res", "flair_res", "vox", "zc", "cells"): np.save(f"{b}/test_{k}.npy", np.load(f"{a}/test_{k}.npy", mmap_mode="r")[:300])
np.save(f"{b}/causal_adj.npy", np.load(f"{a}/causal_adj.npy")); print("stand-in ready")
PY
;;
run) cd $R; CHECK=0 STEPS=40 EVERY=10 FLAT=20 KEEP=20 SAVE=5 EXTRA="--batch 2 --device cpu" exec bash $D/stage306/job306.sh 64 76 77 >> $T/job.log 2>&1;;
twice)
    setsid bash $S/run/rehearse306.sh run & p=$!
    for i in $(seq 1 240); do n=$(ls $R/$D/runs/*_s7[67]/resume.pt 2>/dev/null | wc -l); s=$(grep -h -o 'step *[0-9]*' $R/$D/logs/*_60k_a100_s76.log 2>/dev/null | tail -1 | tr -dc 0-9); [ "$n" = 2 ] && [ "${s:-0}" -ge 20 ] && break; sleep 0.5; done
    kill -9 -- -$p; wait $p 2>/dev/null; echo "killed with seed 76 at step $s"
    bash $S/run/rehearse306.sh run; echo "second start ended with exit $?"; cat $T/job.log; tail -3 $R/$D/logs/*_60k_a100_s7*.log 2>/dev/null; ls $R/$D/stage306/* $R/$D/runs/*;;
esac
