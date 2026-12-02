#!/bin/bash
# Stage 80 on the PC's one GPU: three training workers on disjoint backbones, failing ones first (42 already done),
# then the full scoring once run_failing.sh's interim scoring has finished (both export some of the same runs).
cd "$(dirname "$0")/../../../.."
S=out/burden_feasibility_20261102/causal/stage80
SEEDS="4 9 2 5 10" TRAIN_ONLY=1 bash $S/run_stage80.sh > $S/worker1.log 2>&1 &
SEEDS="7 14 3 6 11" TRAIN_ONLY=1 bash $S/run_stage80.sh > $S/worker2.log 2>&1 &
SEEDS="8 15 12 13" TRAIN_ONLY=1 bash $S/run_stage80.sh > $S/worker3.log 2>&1 &
wait
tail -1 $S/worker1.log $S/worker2.log $S/worker3.log
for i in $(seq 240); do [ -f $S/summary_failing.txt ] && break; sleep 30; done
bash $S/run_stage80.sh > $S/run_stage80.log 2>&1
tail -12 $S/run_stage80.log
