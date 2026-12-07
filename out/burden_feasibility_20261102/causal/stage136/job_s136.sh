#!/bin/bash
# Stage 136's rerun job (HANDOFF section 6, 5 Dec about 21:30). The first job, burden-s136-ae16, was preempted at 19:30
# by Run:ai's bin packing and restarted from the top; stage 123's job.sh then found the first attempt's run folders,
# each ae_bank.py stopped ("exists"), and the job ended with no run finished. This wrapper makes a restart safe: each
# time the pod starts, a seed whose log ends in DONE is kept; any other seed's run folder and log from an earlier start
# go to runs/stage136_preempted/ (stamped with the time; nothing is deleted), and stage 123's job.sh, unchanged, trains
# those seeds again from step 0. On the cluster it sits in stage136/, beside stage123/:
#   bash out/burden_feasibility_20261102/stage136/job_s136.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=ssl_ae_recon_restail_t104_causal_nofield_fixedpos_c16_20k_a100_s
aside=$D/runs/stage136_preempted
stamp=$(date +%Y%m%dT%H%M%S)
todo=()
for s in 76 77 78 79 80; do
    n=$A$s
    if grep -qsx DONE "$D/logs/$n.log"; then
        echo "$(date '+%F %T') s$s finished in an earlier start; kept"
        continue
    fi
    if [ -e "$D/runs/$n" ] || [ -e "$D/logs/$n.log" ]; then
        mkdir -p "$aside"
        if [ -e "$D/runs/$n" ]; then mv "$D/runs/$n" "$aside/$n.$stamp"; fi
        if [ -e "$D/logs/$n.log" ]; then mv "$D/logs/$n.log" "$aside/$n.$stamp.log"; fi
        echo "$(date '+%F %T') s$s: an unfinished earlier start moved to $aside (stamp $stamp)"
    fi
    todo+=("$s")
done
if [ ${#todo[@]} = 0 ]; then
    echo "$(date '+%F %T') all five runs had finished; nothing to train"
    exit 0
fi
echo "$(date '+%F %T') stage 136 rerun on $(hostname): seeds ${todo[*]}"
bash "$D/stage123/job.sh" 16 "${todo[@]}"
