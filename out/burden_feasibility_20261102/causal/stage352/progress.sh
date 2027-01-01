#!/bin/bash
# Stage 352: where both parts stand. Prints steps and marks only, no outcome.
cd "$(dirname "$0")" || exit 1
date '+%F %T'; echo "PART 1 (lab PC; chain $(kill -0 "$(cat sim.pid)" 2> /dev/null && echo running || echo NOT running))"; tail -n 3 sim.log
for f in ../../logs/*_c8_20k_reconly_s*.log; do s=${f##*_s}; echo "seed ${s%.log}: $(grep -qx DONE "$f" && echo finished || grep -aE '^step +[0-9]+ global' "$f" | tail -n 1 | awk '{print "step", $2, "of 20000,", $NF}')"; done
echo "PART 2 (Run:ai; watcher $(kill -0 "$(cat wait.pid)" 2> /dev/null && echo running || echo NOT running))"; tail -n 1 wait.log
ssh -n -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "cd /nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni; for f in logs/adni_n4_192_F16_g*_aerecon_scanonly_s42.log; do g=\${f#*F16_}; echo \"\${g%%_*}: \$(tail -c 6000 \$f | grep -aE '^step +[0-9]+ global' | tail -n 1 | awk '{print \"step\", \$2, \"of 20000,\", \$NF}')\"; done; tail -qn 1 logs/stage352_0[0-3].log logs/stage352_score.log 2> /dev/null | cut -c1-200"
