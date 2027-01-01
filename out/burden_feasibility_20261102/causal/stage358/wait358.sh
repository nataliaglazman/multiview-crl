#!/bin/bash
# Stage 358 watcher, started from memory by submit358.sh. Follows the one CPU job by its own log (Run:ai's list misreports), copies the group results back (each checked for subject
# IDs) and reads the rule into causal/stage358/rules.txt. Read-only on the cluster.
set -uo pipefail
S=${S358_HOME:-/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage358}
PY=${S358_PY:-/home/ng24/miniconda3/envs/monai_env/bin/python} HOST=aicheadnode R=${S358_REMOTE:-/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni}  # tests set these
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
say() { echo "$(date '+%F %H:%M') $*"; }
seen=""
while true; do
    state=$(remote "tail -n 1 $R/logs/stage358.log 2> /dev/null | cut -c1-200; echo \"starts \$(grep -ac ' stage 358 on ' $R/logs/stage358.log 2> /dev/null), regions \$(cat $R/stage358/logs/build_*.log 2> /dev/null | grep -c '^region'), reads \$(ls $R/stage358/parts 2> /dev/null | grep -c 'pkl\$')\"")
    [ -n "$state" ] && [ "$state" != "$seen" ] && say "$(tr '\n' ';' <<< "$state")" && seen=$state
    case "$state" in *"JOB DONE"*) break ;; *"JOB FAILED"*) break ;; esac
    sleep "${S358_POLL:-60}"
done
mkdir -p "$S/logs"
for f in $(remote "cd $R && ls stage358/score.json stage358/logs/*.log logs/stage358.log 2> /dev/null"); do
    n=$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f")
    case "$f" in *score.json) to=$S/ ;; *) to=$S/logs/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$to"; else echo "not copied (looks like a subject ID on $n lines): $f"; fi
done
case "$state" in *"JOB FAILED"*) say "the job failed; its logs are in $S/logs"; exit 1 ;; esac
cd "$S" && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$S/../stage317:$S/../stage305:$S/../stage342 "$PY" lists358.py rules score.json --summary rules.txt
say "wait358.sh done"
