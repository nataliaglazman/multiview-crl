#!/bin/bash
# Stage 154: submits burden-s154 once stage 148's job has ended, with the user's OK (7 Dec about 23:10: "Yes, after
# 148"). Read-only until then: every five minutes it reads the end of stage 148's cluster log. Once that log ends with
# DONE, it waits for a working runai login on the head node (the token had expired at 23:05), then runs
# submit_s154.sh, which makes all its checks again and starts wait_s154.sh. It stops without submitting if stage 148's
# logs show a traceback or a missing input, or after MAX hours (default 36).
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
S=$D/causal/stage154
MAX=${MAX:-36}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
start=$(date +%s)
late() { [ $(($(date +%s) - start)) -gt $((MAX * 3600)) ]; }
echo "$(date '+%F %T') waiting for stage 148's job to end"
while true; do
    last=$(remote "tail -n 1 $R/adni/logs/stage148.log 2> /dev/null")
    case "$last" in *" DONE"*) break ;; esac
    errors=$(remote "cat $R/adni/logs/stage148.log $R/adni/stage148/logs/*.log 2> /dev/null | grep -c -E 'Traceback|^missing'")
    if [ "${errors:-0}" -gt 0 ]; then
        echo "$(date '+%F %T') stage 148's logs show $errors errors: not submitting"
        exit 1
    fi
    late && { echo "$(date '+%F %T') stage 148 has not ended after $MAX hours: not submitting"; exit 1; }
    sleep 300
done
echo "$(date '+%F %T') stage 148's job has ended"
told=0
while true; do
    listing=$(remote "runai training standard list --project nglazman 2>&1")
    status=$?
    if [ $status -eq 0 ] && ! grep -qiE 'authentication failed|token has expired|runai login' <<< "$listing"; then break; fi
    if [ $told = 0 ]; then
        echo "$(date '+%F %T') runai is not logged in on $HOST: waiting for runai login there"
        told=1
    fi
    late && { echo "$(date '+%F %T') no runai login after $MAX hours: not submitting"; exit 1; }
    sleep 300
done
echo "$(date '+%F %T') runai works; submitting stage 154"
bash "$S/submit_s154.sh"
