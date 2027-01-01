#!/bin/bash
# Stage 320 watcher; start it from memory: bash -c "$(cat wait320.sh)". Follows the one CPU job by its own log (Run:ai's list
# misreports), copies the aggregates back (each checked for subject IDs) and reads the rules into causal/stage320/rules.txt.
set -uo pipefail
S=${S320_HOME:-/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage320}
PY=/home/ng24/miniconda3/envs/monai_env/bin/python HOST=aicheadnode R=${S320_REMOTE:-/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni}  # tests set both
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
say() { echo "$(date '+%F %H:%M') $*"; }
seen=""
while true; do
    state=$(remote "tail -n 1 $R/logs/stage320.log 2> /dev/null | cut -c1-200; echo \"starts \$(grep -ac ' stage 320 on ' $R/logs/stage320.log 2> /dev/null); \$(cat $R/stage320/logs/*.log 2> /dev/null | grep -aE '^(PEOPLE|TEST|GRAPHS|SCORE)' | tail -n 1 | cut -c1-90)\"")
    [ -n "$state" ] && [ "$state" != "$seen" ] && say "$(tr '\n' ';' <<< "$state")" && seen=$state
    case "$state" in *"JOB DONE"*) break ;; *"JOB FAILED"*) exit 1 ;; esac
    sleep "${S320_POLL:-60}"
done
mkdir -p "$S/logs"
for f in $(remote "cd $R && ls stage320/score.json stage320/logs/*.log logs/stage320.log"); do
    n=$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f")
    case "$f" in *score.json) to=$S/ ;; *) to=$S/logs/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$to"; else echo "not copied (looks like a subject ID on $n lines): $f"; fi
done
cd "$S" && PYTHONDONTWRITEBYTECODE=1 "$PY" graph320.py rules score.json --homes homes.json --summary rules.txt
say "wait320.sh done"
