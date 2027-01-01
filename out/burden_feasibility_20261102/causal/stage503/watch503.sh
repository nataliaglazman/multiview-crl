#!/bin/bash
# Stage 503: waits for the job's own log on the cluster to say something; group lines only.   bash watch503.sh steps | end
source /home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage368/resources.sh
JOB=$R/adni/logs/stage503.log RUN=$R/adni/logs/adni_n4_96_codebatch_predict0_aimblend503_c512_20k_j1p5_aeenc_scanonly_s42.log
case "$1" in steps) want="grep -a -E '^step +500 global|resumed at step' $RUN; grep -a -E 'FAILED|NOT TRAINED' $JOB" ;; end) want="grep -a -E 'JOB DONE|JOB FAILED' $JOB" ;; esac
until got=$(timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$want 2> /dev/null" < /dev/null 2> /dev/null); [ -n "$got" ]; do sleep 45; done
date '+%T'; cut -c1-200 <<< "$got"
timeout 40 ssh -o BatchMode=yes "$HOST" "cut -c1-230 $JOB | tail -n 14; grep -a '^second task' $RUN | tail -n 2 | cut -c1-150; grep -a -E '^step +[0-9]+ global' $RUN | tail -n 1" < /dev/null
