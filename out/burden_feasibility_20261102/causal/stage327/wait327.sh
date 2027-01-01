#!/bin/bash
# Stage 327 watcher, started from memory by submit327.sh. Follows the job by its own log, not Run:ai's list (which has shown
# running jobs as failed). When it is done, copies the totals back (the logs each checked for subject IDs) and writes the
# rules' verdict to causal/stage327/rules.txt.
set -uo pipefail
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage327
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
HOST=aicheadnode R=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
say() { echo "$(date '+%F %H:%M') $*"; }
k=0
while true; do
    last=$(remote "tail -n 1 $R/adni/logs/stage327.log 2> /dev/null; tail -qn 1 $R/adni/stage327/logs/*.log 2> /dev/null" | cut -c1-200)
    case "$last" in
        *"JOB FAILED"*) say "$last"; say "the job failed; nothing is read"; exit 1 ;;
        *"JOB DONE"*) break ;;
    esac
    [ $((k++ % 10)) = 0 ] && say "$(tr '\n' ';' <<< "$last")"
    sleep "${S327_POLL:-60}"
done
say "job done"
mkdir -p "$S/out" "$S/logs"
scp -q -o BatchMode=yes "$HOST:$R/adni/stage327/out/reads.npz" "$HOST:$R/adni/stage327/out/gates.json" "$S/out/" || { say "the totals did not copy"; exit 1; }
for f in logs/stage327.log stage327/logs/codes.log stage327/logs/score.log; do
    if [ "$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f")" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "$S/logs/"; else echo "not copied (holds a subject ID): $f"; fi
done
"$PY" "$S/rules327.py" "$S/out/reads.npz" "$S/out/gates.json" "$S/rates.csv" "$S/score.json" "$S/rules.txt"
say "wait327.sh done"
