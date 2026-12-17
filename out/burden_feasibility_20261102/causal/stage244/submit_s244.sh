#!/bin/bash
# Stage 244's scorer (rules in causal/stage244/NOTES.md, with correction 1): one CPU-only Run:ai job, burden-s244,
# running job_s244.sh, then wait_s244.sh, which copies back score.json (per-code and per-width numbers) and the log.
# Read-only checks first: the stand-in test passed; the cluster's stage107/adni_purepy.py is the PC's; stage 150's
# fifteen 2 mm exports, the manifest and the anchor table exist; no burden-s244 job, no adni/stage244/score.json and
# no stage244 log yet. Then it copies score244.py and job_s244.sh into stage244/ (checksums checked), submits and
# starts wait_s244.sh. No ADNI data moves. DRY=1: checks only. Submit only with the user's OK.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage244
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
JOB=burden-s244
LOG=stage244.log
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { [ "$(remote "sha256sum $1" | cut -c1-64)" = "$(sha256sum "$2" | cut -c1-64)" ]; }
grep -q "TEST SCORE244 PASSES" "$S/test_score244.log" 2> /dev/null || { echo "test_score244.py has not passed"; exit 1; }
same "$R/stage107/adni_purepy.py" "$D/causal/stage107/adni_purepy.py" || { echo "stage107/adni_purepy.py differs"; exit 1; }
need="bank_n4_64/manifest.csv stage105/anchors.csv"
for u in 32 64 128 512 1024; do
    for s in 42 1 2; do need="$need stage150/c$u/exports/adni_n4_96_codebatch_predict1_c${u}_20k_j3_s$s.npz"; done
done
missing=$(remote "cd $A && for f in $need; do test -s \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1") \
    || { echo "runai cannot list jobs (log in on $HOST with runai login?):"; echo "$jobs" | tail -3; exit 1; }
! grep -qE "(^|[[:space:]])$JOB([[:space:]]|$)" <<< "$jobs" || { echo "a $JOB job already exists"; exit 1; }
! remote "test -e $A/stage244/score.json" || { echo "adni/stage244/score.json already exists"; exit 1; }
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
run remote "mkdir -p $R/stage244"
for f in score244.py job_s244.sh; do copy "$S/$f" "stage244/$f"; done
cmd="cd $REPO && bash $D/stage244/job_s244.sh >> $D/logs/$LOG 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 8 --cpu-core-limit 8 --cpu-memory-request 16G --cpu-memory-limit 32G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" = 1 ]; then
    echo "dry run: nothing copied or submitted"
else
    echo "submitted $JOB"
    mkdir -p "$S/run"; setsid nohup bash "$S/wait_s244.sh" >> "$S/run/wait.log" 2>&1 < /dev/null &
    echo "wait_s244.sh started (PID in $S/run/wait.pid)"
fi
