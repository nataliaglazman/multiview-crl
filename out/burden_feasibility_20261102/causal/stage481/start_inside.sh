#!/bin/bash
# Started inside a cluster job that is already up: the frozen job_score481.sh net as it is, one thread a process (several threads hung in stage 355's jobs; the numbers do not depend on it).
cd "$(dirname "$0")/../../.." || exit 1
D=out/burden_feasibility_20261102; A=$D/adni
[ -s $A/stage481/DONE_B42 ] && [ ! -e $A/logs/stage481_net.log ] || { echo "not started: the training is not done, or the scoring has begun already"; exit 1; }
mkdir -p $A/stage481/bin
{ echo '#!/bin/bash'; echo 'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1'; echo "exec $(command -v python) \"\$@\""; } > $A/stage481/bin/python && chmod +x $A/stage481/bin/python
PATH=$PWD/$A/stage481/bin:$PATH setsid nohup bash $D/stage481/job_score481.sh net >> $A/logs/stage481_net.log 2>&1 < /dev/null &
sleep 3; echo "started in $(hostname)"
