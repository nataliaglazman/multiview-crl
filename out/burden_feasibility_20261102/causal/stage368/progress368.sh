#!/bin/bash
# Where stage 368 is:  bash progress368.sh
S=$(cd "$(dirname "$0")" && pwd); source "$S/resources.sh"
tail -n 3 "$S/wait.log" 2> /dev/null
remote "cd $R/adni; for f in logs/stage368_*.log; do echo \"\$(basename \$f): \$(tail -n 1 \$f | cut -c1-200)\"; done
for g in g02 g06 g09 g10; do f=logs/adni_n4_192_F16_\${g}_codebatch_predict0_c32_48k_j3_aeenc_scanonly_amigo_s42.log; [ -e \$f ] && echo \"\$g \$(grep -aE '^step +[0-9]+ global' \$f | tail -n 1) | resumed \$(grep -ac '^resumed after' \$f) times\"; done
echo \"GPU minutes: \$(cat stage368/gpu_minutes 2> /dev/null); \$(tail -n 1 stage368/logs/gpu.csv 2> /dev/null)\""
