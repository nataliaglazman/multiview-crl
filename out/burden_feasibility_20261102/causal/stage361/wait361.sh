#!/bin/bash
# Stage 361 watcher; start it from memory: bash -c "$(cat wait361.sh)". Follows the one CPU job by its own log (Run:ai's list
# misreports), copies the aggregates back (each checked for subject IDs) and reads the rules into causal/stage361/rules.txt.
set -uo pipefail
S=${S361_HOME:-/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage361}
PY=/home/ng24/miniconda3/envs/monai_env/bin/python HOST=aicheadnode R=${S361_REMOTE:-/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni}  # tests set these
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
say() { echo "$(date '+%F %H:%M') $*"; }
seen=""
while true; do
    state=$(remote "tail -n 1 $R/logs/stage361.log 2> /dev/null | cut -c1-200; echo \"starts \$(grep -ac ' stage 361 on ' $R/logs/stage361.log 2> /dev/null); \$(cat $R/stage361/logs/*.log 2> /dev/null | grep -aE '^(PEOPLE|TEST|GROUPS|GATE|SCORE)' | tail -n 1 | cut -c1-90)\"")
    [ -n "$state" ] && [ "$state" != "$seen" ] && say "$(tr '\n' ';' <<< "$state")" && seen=$state
    case "$state" in *"JOB DONE"*) break ;; *"JOB FAILED"*) exit 1 ;; esac
    sleep "${S361_POLL:-60}"
done
mkdir -p "$S/logs"
for f in $(remote "cd $R && ls stage361/score.json stage361/logs/*.log logs/stage361.log"); do
    n=$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f")
    case "$f" in *score.json) to=$S/ ;; *) to=$S/logs/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$to"; else echo "not copied (looks like a subject ID on $n lines): $f"; fi
done
cd "$S" && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=${S361_CODE:-$S/../stage320:$S/../stage322} "$PY" groups361.py rules score.json --homes "${S361_KEY:-$S/../stage320/homes.json}" --summary rules.txt
say "wait361.sh done"
