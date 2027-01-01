#!/bin/bash
# Stage 315's watcher, on the PC: waits for the nine runs (their DONE files) and for stage 313 to be scored and read, submits the
# scoring job, waits for it, copies back the group results (each checked for subject IDs) and reads the rules into
# score/rules.txt. Lines to look for: "LOOK" (a run with an error, or a log that has not moved for an hour), "LOGIN" (Run:ai's
# login has expired; it keeps trying) and "END" (finished). Stage 313's watcher, adapted; a scoring job that the scheduler moves
# (exit 143 or 137) is waited for again. Start it detached, from memory:
#   cd causal/stage315 && setsid nohup bash -c "$(cat wait_s315.sh)" > wait.log 2>&1 < /dev/null &
set -uo pipefail
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage315
R=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "$@"; }
say() { echo "$(date '+%F %H:%M:%S') $*"; }
last=0
looked=""
while true; do  # the runs
    status=$(remote bash -s < "$S/status315.sh" 2> /dev/null)
    [ "$(grep -c '^P[0-9]*_s' <<< "$status")" = 9 ] || { say "no answer from the cluster; trying again"; sleep 300; continue; }
    n=$(grep -c ' DONE' <<< "$status")
    look=$(grep -E 'errors [1-9]|log moved [0-9]{5,} s ago|log moved (3[6-9]|[4-9][0-9])[0-9]{2} s ago' <<< "$status" | cut -d' ' -f1 | tr '\n' ' ')
    if [ -n "$look" ] && [ "$look" != "$looked" ]; then say "LOOK: $look"; grep -E "^($(tr ' ' '|' <<< "${look% }")) " <<< "$status" | sed 's/^/    /'; looked=$look; fi
    if [ "$n" -gt "$last" ] || [ $(( $(date +%s) / 600 % 6 )) = 0 ]; then say "$n of 9 done"; grep -v ' DONE' <<< "$status" | sed 's/^/    /'; fi
    last=$n
    [ "$n" = 9 ] && break
    sleep 600
done
while true; do  # the scoring job; an expired login, a lost connection or stage 313 still being scored is tried again
    bash "$S/score/submit_score.sh" > "$S/score/submit_score.log" 2>&1
    code=$?
    say "submit_score.sh: exit $code: $(tail -1 "$S/score/submit_score.log" | cut -c1-200)"
    [ "$code" = 0 ] && break
    [ "$code" = 6 ] && say "LOGIN: Run:ai's login has expired; the scoring job waits until it is renewed"
    grep -q "already exists" "$S/score/submit_score.log" && break
    grep -qE "tests fail|gate N|does not record|not the pinned|does not name|REFUSED" "$S/score/submit_score.log" && { say "END: the scoring job was not submitted"; exit 1; }
    sleep 600
done
quiet=0
moved=0
while true; do
    sleep 60
    state=$(remote "tail -n 1 $R/adni/logs/stage315_score.log 2> /dev/null | cut -c1-200; echo '|'; cat $R/adni/stage315/score/logs/exits.txt 2> /dev/null | tail -1; echo '|'; grep -c . $R/adni/stage315/score/logs/exits.txt 2> /dev/null" 2> /dev/null | tr '\n' ' ')
    [ -n "$state" ] || continue
    ends=$(awk -F'|' '{print $3 + 0}' <<< "$state")
    if grep -qE "exit (143|137)" <<< "$state"; then
        [ "$ends" -gt "$moved" ] && { say "the scheduler moved the scoring job; waiting for its next start"; moved=$ends; }
    elif grep -qE "exit [0-9]+" <<< "$state"; then break; fi
    quiet=$((quiet + 1)); [ $((quiet % 10)) = 0 ] && say "scoring: $state"
    [ "$quiet" = 180 ] && say "LOOK: the scoring job has not ended after three hours"
done
say "scoring: $state"
mkdir -p "$S/score/logs"
for f in score.json $(remote "cd $R/adni/stage315/score && ls logs/*.log parts/curves.json 2> /dev/null") ../../logs/stage315_score.log; do
    k=$(remote "test -f $R/adni/stage315/score/$f && { grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/stage315/score/$f || true; } || echo missing")
    to=$S/score/logs/; [ "$f" = score.json ] && to=$S/score/
    if [ "$k" = 0 ]; then scp -q -o BatchMode=yes "aicheadnode:$R/adni/stage315/score/$f" "$to"; else say "not copied ($k): $f"; fi
done
if grep -q "stage 315 scoring DONE" "$S/score/logs/stage315_score.log" 2> /dev/null; then
    cd "$S/score" && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:../../stage313/score:../../stage311 OMP_NUM_THREADS=2 "$PY" score315.py rules score.json --sim sim_summary.json --first ../../stage313/score/rules.json --dir .
    say "END: the rules are read"
else
    say "END: the scoring job did not finish; the rules are not read"
fi
