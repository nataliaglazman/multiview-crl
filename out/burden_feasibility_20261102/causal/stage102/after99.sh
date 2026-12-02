#!/bin/bash
# Stage 102: wait while stage 99's watcher or scoring runs (at most 12 hours), then while any other heavy scoring runs
# on the PC (at most 3 hours), then run.sh, and print the summary.
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
deadline=$(( $(date +%s) + 12 * 3600 ))
while pgrep -f 'stage99/wait_and_score\.sh|score_stage99\.sh' > /dev/null; do
    if [ "$(date +%s)" -gt "$deadline" ]; then echo "$(date '+%d %H:%M') stage 99 still running after 12 hours; not running"; exit 1; fi
    sleep 300
done
waited=0
while pgrep -f 'chart_check\.py|causal_bundle\.py|pool_check\.py|panel_check\.py|tabular_benchmark|section_complete\.py|backbone_chart\.py' > /dev/null; do
    if [ "$waited" -ge 180 ]; then echo "$(date '+%d %H:%M') still busy after 3 hours; running anyway"; break; fi
    sleep 300
    waited=$((waited + 5))
done
echo "$(date '+%d %H:%M') stage 102 starts"
bash $D/causal/stage102/run.sh > $D/causal/stage102/run.log 2>&1
status=$?
echo "$(date '+%d %H:%M') run.sh exit $status"
tail -4 $D/causal/stage102/run.log
[ -f $D/causal/stage102/summary.txt ] && head -8 $D/causal/stage102/summary.txt
exit $status
