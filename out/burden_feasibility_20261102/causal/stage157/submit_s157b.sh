#!/bin/bash
# Stage 157 (rules in HANDOFF section 6, written 8 Dec about 09:35, before any result): step 2's 20-unit
# autoencoders at 1 mm and 2 mm (burden-s157-ae) and step 3's smoke run (burden-s157-smoke), two Run:ai A100 jobs. Run on the PC with the user's OK.
# Read-only checks first: the tests on the PC (warm157.py's resume gate among them, about 4 minutes), runai's login
# and no job of either name, the cluster's tracked warm.py, flags, adni_width.py and code_audit.py, the 1 mm bank
# with its residuals and the 2 mm bank, and no step 2 or smoke output yet. Then it copies the code (checksums checked; warm157.py beside
# the tracked warm.py, as it reads reference/flags.txt from its own folder), submits, and starts wait_s157b.sh.
# DRY=1 makes the checks and prints the rest. ONLY=ae or ONLY=smoke submits one of the two.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage157
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
O=$A/stage157
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
ONLY=${ONLY:-both}
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
pinned() { # PATH HASH12, on the cluster
    local there
    there=$(remote "sha256sum $1 2> /dev/null" | cut -c1-12)
    [ "$there" = "$2" ] || { echo "$1 is ${there:-missing}, not $2"; exit 1; }
    echo "$(basename "$1") is $2"
}
case $ONLY in both | ae | smoke) ;; *) echo "ONLY must be ae or smoke"; exit 1 ;; esac
for t in test_warm157.py test_train_ae.py test_stage157bc.py; do
    PYTHONPATH=$D:out/regional_pilot_20261028/shim:. "$PY" -m unittest -q "$S/$t" > /dev/null 2>&1 \
        || { echo "$t fails on the PC"; exit 1; }
done
echo "the tests pass on the PC (warm157.py: a run stopped and resumed equals the run uninterrupted, and the tracked warm.py)"
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in: $jobs"; exit 1; fi
for job in burden-s157-ae burden-s157-smoke; do
    ! grep -q "$job " <<< "$jobs" || { echo "a job named $job already exists"; exit 1; }
done
pinned "$R/warm.py" 69506dc92387
pinned "$R/reference/flags.txt" a23eea8a2191
pinned "$R/stage90/adni_width.py" 04369a9e05ec
pinned "$R/code_audit.py" c969414df558
needed="$A/bank_n4_192/manifest.csv"
for split in train val test; do
    needed+=" $A/bank_n4_192/${split}_ids.npy"
    for key in t1 flair; do needed+=" $A/bank_n4_192/${split}_$key.npy $A/bank_n4_192/${split}_${key}_res.npy"; done
    needed+=" $A/bank_n4_96/${split}_ids.npy $A/bank_n4_96/${split}_t1.npy $A/bank_n4_96/${split}_flair.npy"
done
missing=$(remote "for f in $needed; do test -s \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
remote "grep -q 'stage 157 step 1 DONE' $A/logs/stage157a.log" || { echo "step 1's log does not end in DONE"; exit 1; }
remote "! ls -d $O/ae*_u20_s* $A/runs/adni_n4_192_codebatch_predict1_c20_smoke $O/smoke.json 2> /dev/null | grep -q ." \
    || { echo "a step 2 or smoke output already exists on the cluster"; exit 1; }
echo "inputs present; no step 2 or smoke output yet; checks passed"
copy() { # LOCAL REMOTE: copy unless REMOTE already matches; an existing different REMOTE stops the submission
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2 2> /dev/null || true" | cut -c1-64)
    if [ "$there" = "$here" ]; then echo "$(basename "$2") already matches (${here:0:12})"; return; fi
    [ -z "$there" ] || { echo "$2 exists and differs (${there:0:12} vs ${here:0:12})"; exit 1; }
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then
        there=$(remote "sha256sum $2" | cut -c1-64)
        [ "$there" = "$here" ] || { echo "checksum differs for $2"; exit 1; }
        echo "copied $(basename "$2") (${here:0:12})"
    fi
}
run remote "mkdir -p $R/stage157 $O/logs $A/logs"
for f in train_ae.py job_s157b.sh job_s157c.sh smoke.py smoke_read.py; do copy "$S/$f" "$R/stage157/$f"; done
copy "$S/warm157.py" "$R/warm157.py"
submit() { # JOB COMMAND
    run remote "runai training standard submit $1 --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
        --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$2\""
}
# >> so that a restarted pod appends to the job's log
[ "$ONLY" = smoke ] || submit burden-s157-ae "cd $REPO && bash $D/stage157/job_s157b.sh >> $D/adni/logs/stage157b.log 2>&1"
[ "$ONLY" = ae ] || submit burden-s157-smoke "cd $REPO && bash $D/stage157/job_s157c.sh smoke >> $D/adni/logs/stage157c_smoke.log 2>&1"
if [ "${DRY:-0}" != 1 ]; then
    ONLY=$ONLY nohup bash "$S/wait_s157b.sh" > "$S/wait_s157b.log" 2>&1 &
    echo "submitted ($ONLY); wait_s157b.sh is watching in the background (log $S/wait_s157b.log)"
fi
