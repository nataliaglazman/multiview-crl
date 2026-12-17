#!/bin/bash
# Stage 239's measure (rules in causal/stage239/NOTES.md, the 16 Dec 16:20 amendment): one CPU-only Run:ai job,
# burden-s239, running job_measure239.sh, then wait_s239.sh, which copies back meas.json (per-box numbers) and the log.
# Part of the redesign the user chose ("Scale-curve redesign": PC calibration plus one small cluster CPU job).
# Read-only checks first: the stand-in test passed; the cluster's stage221/score221.py is the PC's; stage 218's three
# 160,000-step exports and the bank's subject lists exist; no burden-s239 job, no adni/stage239/meas.json and no
# stage239 log yet. Then it copies twonn239.py and job_measure239.sh into stage239/ (checksums checked), submits and
# starts wait_s239.sh. No ADNI data moves. DRY=1: checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage239
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
JOB=burden-s239
LOG=stage239.log
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { [ "$(remote "sha256sum $1" | cut -c1-64)" = "$(sha256sum "$2" | cut -c1-64)" ]; }
grep -q "TEST TWONN239 PASSES" "$S/test_twonn239.log" 2> /dev/null || { echo "test_twonn239.py has not passed"; exit 1; }
same "$R/stage221/score221.py" "$D/causal/stage221/score221.py" || { echo "stage221/score221.py differs"; exit 1; }
need="bank_n4_96/train_ids.npy bank_n4_96/val_ids.npy bank_n4_96/test_ids.npy"
for s in 42 1 2; do need="$need stage218/exports/s${s}_160k.npz"; done
missing=$(remote "cd $A && for f in $need; do test -s \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1") \
    || { echo "runai cannot list jobs (log in on $HOST with runai login?):"; echo "$jobs" | tail -3; exit 1; }
! grep -qE "(^|[[:space:]])$JOB([[:space:]]|$)" <<< "$jobs" || { echo "a $JOB job already exists"; exit 1; }
! remote "test -e $A/stage239/meas.json" || { echo "adni/stage239/meas.json already exists"; exit 1; }
! remote "test -e $R/logs/$LOG" || { echo "logs/$LOG already exists"; exit 1; }
echo "checks passed"
copy() {
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $R/$2 2> /dev/null || true" | cut -c1-64)
    if [ "$there" = "$here" ]; then echo "$2 already matches (${here:0:12})"; return; fi
    [ -z "$there" ] || { echo "$R/$2 exists and differs"; exit 1; }
    run scp -q -o BatchMode=yes "$1" "$HOST:$R/$2"
    if [ "${DRY:-0}" != 1 ]; then
        [ "$(remote "sha256sum $R/$2" | cut -c1-64)" = "$here" ] || { echo "checksum differs for $2"; exit 1; }
        echo "copied $2 (${here:0:12})"
    fi
}
run remote "mkdir -p $R/stage239"
for f in twonn239.py job_measure239.sh; do copy "$S/$f" "stage239/$f"; done
cmd="cd $REPO && bash $D/stage239/job_measure239.sh >> $D/logs/$LOG 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 8 --cpu-core-limit 8 --cpu-memory-request 16G --cpu-memory-limit 32G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" = 1 ]; then
    echo "dry run: nothing copied or submitted"
else
    echo "submitted $JOB"
    mkdir -p "$S/run"; setsid nohup bash "$S/wait_s239.sh" >> "$S/run/wait.log" 2>&1 < /dev/null &
    echo "wait_s239.sh started (PID in $S/run/wait.pid)"
fi
