#!/bin/bash
# Stage 426: the short rehearsal on the cluster's own card and scans, before the real jobs: both arms' job script, 200 steps with an evaluation every 100, in folders of its own (stage426_speed). It gives the speed,
# the memory and the real step-0 check. Hard stops: 420 s for S, 660 s for T with its patterns; that is .3 GPU hours at most, inside the 11.   Run by send_speed426.sh inside one Run:ai job
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; H=$D/stage426_speed
grep -q "SPEED DONE" $D/adni/logs/stage426_speed.log 2> /dev/null && exit 0
[ -e $D/adni/stage426_speed/started ] && { echo "it was started before: a second start would spend more hours; SPEED DONE (moved)"; exit 0; }
mkdir -p $D/adni/stage426_speed; date > $D/adni/stage426_speed/started
(while sleep 5; do echo "$(date +%s) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)"; done > $D/adni/stage426_speed/card.txt) & watch=$!
export S426_STEPS=200 S426_EVERY=100 S426_SAVE=100 S426_REBUILD=100 S426_PAUSE=1
for a in "S 420" "T 660"; do
    set -- $a; date +"%s starts $1"; S426_LIMIT=$2 bash $H/job_train426.sh $1; date +"%s ends $1"
done
kill $watch
grep -ahE "^step +(0|50|100|150|200) |^step 0 against" $D/adni/stage426_speed/logs/adni*.log | grep -vE '[0-9]{3}_S_[0-9]{3,5}' | cut -c1-260
awk '{gsub(",","");  if ($2 > m) m = $2; u += $3} END {print "largest memory", m, "MiB, mean use", u / NR, "%"}' $D/adni/stage426_speed/card.txt
echo "$(date '+%F %T') SPEED DONE"
