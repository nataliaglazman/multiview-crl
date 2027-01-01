#!/bin/bash
# Stage 350's watcher, started from memory: setsid nohup bash -c "$(cat wait350.sh)" wait350.sh. Waits for thirteen DONE marks, submits the real CPU scoring (which refuses
# unless the mock passed), copies the group results back after a check for subject IDs, and stops. It submits no training, and deletes nothing. A job that says it failed is noted.
set -uo pipefail
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage350
A=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "$@"; }
say() { echo "$(date '+%F %H:%M') $*"; }
cd "$S" || exit 1
seen=""
for _ in $(seq 600); do  # 50 hours
    state=$(remote "ls $A/stage350 | grep -c '^DONE_s'; tail -q -n 1 $A/logs/stage350_a.log $A/logs/stage350_b.log | tr -d '\000' | cut -c1-200") || { sleep 300; continue; }
    [ "$state" != "$seen" ] && say "$(tr '\n' ';' <<< "$state")" && seen=$state
    [ "$(head -n 1 <<< "$state")" = 13 ] && break
    sleep 300
done
[ "$(head -n 1 <<< "$state")" = 13 ] || { say "not all thirteen are done; nothing scored"; exit 1; }
for _ in $(seq 72); do
    grep -q 'submitted burden-s350-score' submitted.txt && break
    bash submit_score350.sh real && break
    sleep 600
done
grep -q 'submitted burden-s350-score' submitted.txt || { say "the scoring could not be submitted"; exit 1; }
for _ in $(seq 1440); do
    last=$(remote "tail -n 1 $A/logs/stage350_real.log 2> /dev/null" | cut -c1-200)
    case "$last" in *"SCORING DONE"*) break ;; *"SCORING FAILED"*) say "$last"; break ;; esac
    sleep 60
done
say "scoring: $last"
back=$(mktemp -d "$S/back.XXXX")
for f in stage350/score.json stage350/result.json stage350/rules_reading.txt stage350/rules_bias_graph.txt logs/stage350_real.log logs/stage350_a.log logs/stage350_b.log; do
    n=$(remote "test -s $A/$f && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $A/$f")
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "aicheadnode:$A/$f" "$back/" || say "not copied: $f ($n)"
done
say "wait350.sh done; results in $back"
