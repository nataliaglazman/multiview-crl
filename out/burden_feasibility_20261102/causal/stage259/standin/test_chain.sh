#!/bin/bash
# Scratch test of stage 259's job.sh on the PC: two seeds, three blocks of 100 steps on the stand-in bank.
#   pass 1: the chain uninterrupted.  pass 2: the same chain, killed in block 2 and started again (a Run:ai move).
# The two passes must end in the same models, and pass 2 must skip block 1 and repeat block 2 from its first step.
set -uo pipefail
X=$(dirname "$(readlink -f "$0")")/tree; cd "$X"
export PATH=/home/ng24/miniconda3/envs/monai_env/bin:$PATH
T=out/burden_feasibility_20261102
export STEPS=100 EVERY=50 BLOCKS=3 BANK=$T/bank_standin
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_n20k_abl_codebatch_predict1_c8_20k_a100
job() { setsid bash $T/stage259/job.sh 6 7 >> $T/logs/stage259_test.log 2>&1 & echo $!; }
echo "$(date +%T) pass 1: uninterrupted"
pid=$(job); while kill -0 "$pid" 2> /dev/null; do sleep 5; done
mkdir -p $T/pass1 && mv $T/runs/${P}_to* $T/pass1/ && mkdir -p $T/pass1/logs && mv $T/logs/${P}_to* $T/logs/stage259_test.log $T/pass1/logs/
echo "$(date +%T) pass 2: killed in block 2, then started again"
pid=$(job)
until grep -qa '^step    50 global' $T/logs/${P}_to060k_s6_standin.log 2> /dev/null; do sleep 2; done
echo "$(date +%T) killing process group $pid: s6 block 2 at $(grep -a '^step' $T/logs/${P}_to060k_s6_standin.log | tail -1 | cut -c1-40)"
kill -9 -- "-$pid"; sleep 3
ls $T/runs | grep _to | sed 's/.*_a100_//' | tr '\n' ' '; echo
pid=$(job); while kill -0 "$pid" 2> /dev/null; do sleep 5; done
echo "$(date +%T) finished"
