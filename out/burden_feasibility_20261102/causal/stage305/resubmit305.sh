#!/bin/bash
# Stage 305: the scoring job again. The first one stopped on 22 Dec at 13:09, in its join, on two wrong array names (NOTES.md);
# nothing was scored. Copies the corrected score305.py, and the two job scripts that name it, over this stage's own copies on
# the cluster, then starts wait305.sh and wait_agree305.sh from memory: one CPU scoring job (burden-s305-score2, its own log),
# then the seed check. No training; no other file changes.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage305/resubmit305.sh      # checks only
set -euo pipefail
cd "$(dirname "$0")"
HOST=aicheadnode R=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102
DRY=${DRY:-0} FILES="score305.py job_score.sh job_agree.sh"
run() { if [ "$DRY" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
sha() { sha256sum "$1" | cut -c1-12; }
refuse() { echo "REFUSED: $*"; exit 1; }
for job in job_score.sh job_agree.sh; do grep -q "stage305/score305.py:$(sha score305.py) " $job || refuse "$job does not name this score305.py"; done
grep -q "stage305/agree305.py:$(sha agree305.py) " job_agree.sh || refuse "job_agree.sh does not name this agree305.py"
want="CHECKED AGAIN"; for f in $FILES agree305.py wait305.sh wait_agree305.sh; do want="$want $f $(sha "$f")"; done
grep -qxF "$want" checks.txt || refuse "checks.txt has no line for these files: $want"
echo "the tests were run on these files"
for p in wait.pid wait_agree.pid; do if kill -0 "$(cat $p)" 2> /dev/null; then refuse "a waiter still runs (PID $(cat $p))"; fi; done
theirs=$(remote "cd $R/stage305 && sha256sum region305.py curve305.py job_train.sh geo16.npz agree305.py | awk '{print \$2, substr(\$1, 1, 12)}'")
for f in region305.py curve305.py job_train.sh geo16.npz agree305.py; do grep -qx "$f $(sha "$f")" <<< "$theirs" || refuse "the cluster's $f is not this one"; done
state=$(remote "cd $R/adni; ls stage305 | grep -c '^DONE_'; tail -n 1 logs/stage305_score.log; ls stage305/score.json stage305/agree.json logs/stage305_score2.log logs/stage305_agree.log 2> /dev/null || true")
[ "$(head -n 1 <<< "$state")" = 48 ] || refuse "not all 48 runs are done"
grep -q "SCORING FAILED: join: KeyError: 'train_T1" <<< "$state" || refuse "the first scoring job did not stop where expected"
[ "$(wc -l <<< "$state")" = 2 ] || refuse "a score or a second log exists: $state"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai cannot list jobs: $jobs"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" && refuse "runai is not logged in"
grep -qE 'burden-s305-(score2|agree)' <<< "$jobs" && refuse "a second scoring job or a seed-check job exists"
echo "checks passed: 48 runs done, the first scoring job stopped in its join, nothing scored"
for f in $FILES; do
    run scp -q -o BatchMode=yes "$f" "$HOST:$R/stage305/$f"
    [ "$DRY" = 1 ] || [ "$(remote "sha256sum $R/stage305/$f" | cut -c1-12)" = "$(sha "$f")" ] || refuse "$f was not copied whole"
done
if [ "$DRY" = 1 ]; then echo "+ start wait305.sh and wait_agree305.sh with S305_TRY=2"; exit 0; fi
export S305_TRY=2
setsid nohup bash -c "$(cat wait305.sh)" > wait2.log 2>&1 < /dev/null &
echo $! > wait.pid
setsid nohup bash -c "$(cat wait_agree305.sh)" > wait_agree2.log 2>&1 < /dev/null &
echo $! > wait_agree.pid
echo "started: scoring (PID $(cat wait.pid), log wait2.log), then the seed check (PID $(cat wait_agree.pid), log wait_agree2.log)"
