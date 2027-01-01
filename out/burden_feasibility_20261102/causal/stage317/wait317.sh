#!/bin/bash
# Stage 317 watcher; start it from memory: bash -c "$(cat wait317.sh)". Follows the one CPU job by its own log (Run:ai's list
# misreports), copies the aggregates back (each checked for subject IDs) and reads the rules into causal/stage317/rules.txt.
set -uo pipefail
S=${S317_HOME:-/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage317}
PY=/home/ng24/miniconda3/envs/monai_env/bin/python HOST=aicheadnode R=${S317_REMOTE:-/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni}  # tests set both
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
say() { echo "$(date '+%F %H:%M') $*"; }
seen=""
while true; do
    state=$(remote "tail -n 1 $R/logs/stage317.log 2> /dev/null | cut -c1-200; echo \"starts \$(grep -ac ' stage 317 on ' $R/logs/stage317.log 2> /dev/null), codes \$(ls $R/stage317/codes 2> /dev/null | wc -l), reads \$(ls $R/stage317/parts 2> /dev/null | grep -c 'pkl\$')\"")
    [ -n "$state" ] && [ "$state" != "$seen" ] && say "$(tr '\n' ';' <<< "$state")" && seen=$state
    case "$state" in *"JOB DONE"*) break ;; *"JOB FAILED"*) exit 1 ;; esac
    sleep "${S317_POLL:-60}"
done
mkdir -p "$S/logs"
for f in $(remote "cd $R && ls stage317/score.json stage317/logs/*.log logs/stage317.log"); do
    n=$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f")
    case "$f" in *score.json) to=$S/ ;; *) to=$S/logs/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$to"; else echo "not copied (looks like a subject ID on $n lines): $f"; fi
done
cd "$S" && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$S/../stage305 "$PY" plain317.py rules score.json --summary rules.txt
say "wait317.sh done"
