#!/bin/bash
# Stage 285's move of its queued seeds from CREATE to Run:ai (rules in causal/stage285/NOTES.md, written 21 Dec 08:25
# before any result; on 21 Dec the user asked, in another session, "same for stage 285"). Only after the user's OK for
# both the cancellation on CREATE and the Run:ai submission.
# Checks first: the CREATE connection; which of seeds 168-170 are still pending in job 39443507 (only those move; a
# seed that has started stays on CREATE); the code and the main bank are the same on CREATE and Run:ai; stage 275's
# trainer and parcels on CREATE have the PC's checksums; job285.sh is the one NOTES.md names; no run, log, folder or
# job of these names on Run:ai. Then cancels the moving seeds' pending CREATE tasks (and checks they are gone), copies
# stage 275's trainer, the parcels and job285.sh into the Run:ai checkout (checksums compared), submits one A100 job
# per moved seed (burden-s285-s{seed}; 12 CPU cores and 48 GB, as on CREATE), stops wait.sh and starts wait2.sh.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage285/runai/submit285.sh      # checks only
set -euo pipefail
cd "$(dirname "$0")/../../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage285
JOB=39443507
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
CM=/run/user/$(id -u)/cm-create
TC=/scratch/users/k24058220/crl-2/multiview-crl
P=ssl_geo16pb_untied_nores_nb1999_t104_causal_nofield_fixedpos_codebatch_c8x16_40k_a100
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
dst() { ssh -o BatchMode=yes -o ConnectTimeout=30 -o ControlPath="$CM" create "$1"; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
}
dst true > /dev/null 2>&1 || { echo "no connection to CREATE (open one with the portal approval first)"; exit 1; }
pending=$(dst "squeue -h -r -j $JOB -t PENDING -o %K")
MOVED=""
for s in 168 169 170; do if grep -qx "$s" <<< "$pending"; then MOVED="$MOVED $s"; fi; done
MOVED=${MOVED# }
[ -n "$MOVED" ] || { echo "none of seeds 168-170 is still pending on CREATE: nothing to move"; exit 1; }
echo "pending on CREATE, to move: $MOVED"
LIST='find training data models utils eval out/regional_pilot_20261028/shim -name "*.py" -not -path "*/__pycache__/*" | xargs sha256sum; sha256sum out/burden_feasibility_20261102/*.py out/burden_feasibility_20261102/runai_warm.sh out/burden_feasibility_20261102/stage145/*.py'
a=$(dst "cd $TC && $LIST" | LC_ALL=C sort -k2)
b=$(remote "cd $REPO && $LIST" | LC_ALL=C sort -k2)
[ -n "$a" ] && [ "$a" = "$b" ] || { echo "the code differs between CREATE and Run:ai:"; diff <(echo "$a") <(echo "$b") | head; exit 1; }
echo "the code is the same on CREATE and Run:ai ($(wc -l <<< "$a") files)"
BANK='cd out/burden_feasibility_20261102/bank_causal_nofield_fixedpos && sha256sum * | LC_ALL=C sort -k2'
a=$(dst "cd $TC && $BANK")
b=$(remote "cd $REPO && $BANK")
[ -n "$a" ] && [ "$a" = "$b" ] || { echo "the main bank differs between CREATE and Run:ai"; exit 1; }
echo "the main bank is the same on CREATE and Run:ai ($(wc -l <<< "$a") files)"
here=$(sha256sum < $D/causal/stage275/parcel_warm.py; sha256sum < $D/causal/stage151/parcels.npz)
there=$(dst "cd $TC/$D && sha256sum < stage275/parcel_warm.py; sha256sum < stage275/geo_parcels151.npz")
[ "$here" = "$there" ] || { echo "stage 275's trainer or parcels differ between the PC and CREATE"; exit 1; }
echo "stage 275's trainer and parcels on CREATE have the PC's checksums"
[ "$(sha256sum $S/runai/job285.sh | cut -c1-12)" = "$(grep -o 'job285.sh [0-9a-f]\{12\}' $S/NOTES.md | tail -n 1 | cut -c11-)" ] \
    || { echo "job285.sh is not the one NOTES.md names"; exit 1; }
listing=$(remote "ls $R/runs $R/logs")
for s in $MOVED; do
    n=${P}_s$s
    if grep -qE "^$n(\.log)?$" <<< "$listing"; then echo "$n exists on Run:ai"; exit 1; fi
    [ ! -e "$D/runs/$n" ] && [ ! -e "$D/logs/$n.log" ] || { echo "$n exists on the PC"; exit 1; }
done
remote "test ! -e $R/stage285 && test ! -e $R/stage275" || { echo "stage285/ or stage275/ exists on Run:ai"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -qE "burden-s285-" <<< "$jobs"; then echo "a burden-s285 job already exists"; exit 1; fi
echo "checks passed; no stage 285 run, folder or job on Run:ai"
tasks=$(for s in $MOVED; do printf '%s_%s ' $JOB $s; done)
run dst "scancel $tasks"
if [ "${DRY:-0}" != 1 ]; then
    sleep 10
    still=$(dst "squeue -h -r -j $JOB -o %K")
    for s in $MOVED; do if grep -qx "$s" <<< "$still"; then echo "CREATE task ${JOB}_$s is still listed"; exit 1; fi; done
    echo "cancelled on CREATE: $tasks(left there: $(tr '\n' ' ' <<< "$still"))"
fi
run remote "mkdir -p $R/stage275 $R/stage285/logs"
run scp -q -o BatchMode=yes "$D/causal/stage275/parcel_warm.py" "$HOST:$R/stage275/parcel_warm.py"
run scp -q -o BatchMode=yes "$D/causal/stage151/parcels.npz" "$HOST:$R/stage275/geo_parcels151.npz"
run scp -q -o BatchMode=yes "$S/runai/job285.sh" "$HOST:$R/stage285/job285.sh"
if [ "${DRY:-0}" != 1 ]; then
    same "$D/causal/stage275/parcel_warm.py" "$R/stage275/parcel_warm.py"
    same "$D/causal/stage151/parcels.npz" "$R/stage275/geo_parcels151.npz"
    same "$S/runai/job285.sh" "$R/stage285/job285.sh"
    echo "stage 275's trainer, the parcels and job285.sh copied"
fi
for s in $MOVED; do
    cmd="cd $REPO && bash $D/stage285/job285.sh $s >> $D/stage285/logs/job_s$s.log 2>&1"
    run remote "runai training standard submit burden-s285-s$s --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 \
        --gpu-devices-request 1 --cpu-core-request 12 --cpu-core-limit 16 \
        --cpu-memory-request 48G --cpu-memory-limit 96G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
done
if [ "${DRY:-0}" != 1 ]; then
    old=$(cat $S/wait.pid 2> /dev/null || true)
    if [ -n "$old" ] && [ -r /proc/$old/cmdline ] && grep -qa "stage285/wait.sh" /proc/$old/cmdline; then
        kill $(pgrep -P "$old") "$old" 2> /dev/null || true
        echo "stopped wait.sh (PID $old)"
    fi
    # started from memory (bash -c with the script's text), so a later change to wait2.sh cannot alter the watcher
    setsid nohup bash -c "$(cat $S/wait2.sh)" wait2 $JOB "$MOVED" > $S/logs/wait2.log 2>&1 < /dev/null &
    sleep 2
    echo "submitted: $(for s in $MOVED; do printf 'burden-s285-s%s ' $s; done); wait2.sh (PID $(cat $S/wait.pid)) is watching (log $S/logs/wait2.log)"
fi
