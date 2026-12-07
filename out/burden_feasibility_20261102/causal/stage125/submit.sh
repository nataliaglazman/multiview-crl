#!/bin/bash
# Stage 125 (rules in HANDOFF section 6, written 4 Dec about 15:05, before any result): one CPU-only Run:ai job,
# burden-s125-nuisance (32 cores; no GPU, no training). Run on the PC with the user's OK for Run:ai. Read-only checks
# first: runai's login, the job name, no stage 125 output yet, and every input on the cluster. Then it copies
# nuisance.py, job.sh and the pinned adni_audit.py into the cluster's stage125/ (checksums checked; an existing copy
# must already match), submits, and starts fetch.sh in the background. DRY=1 makes the checks and prints the rest.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage125
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
X=$A/stage90
JOB=burden-s125-nuisance
c20=adni_codebatch_predict1_c20_20k_s42
c16=adni_codebatch_predict1_c16_20k_s2
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then
    echo "runai is not logged in on $HOST: $jobs"
    exit 1
fi
! grep -q "$JOB" <<< "$jobs" || { echo "a job named $JOB already exists"; exit 1; }
remote "test ! -e $A/stage125" || { echo "$A/stage125 already exists"; exit 1; }
needed="$A/bank_n4_64/manifest.csv $A/stage105/anchors.csv"
for split in train val test; do
    needed+=" $A/bank_n4_64/${split}_ids.npy $A/bank_n4_64/${split}_t1.npy $A/bank_n4_64/${split}_flair.npy"
done
needed+=" $X/c/exports/$c20.npz $X/c2/exports/$c16.npz $A/stage112/floors/$c20.npz $A/stage112/floors/$c16.npz"
needed+=" $X/c/charts/${c20}_u14.npz $X/c2/charts/${c16}_u11.npz"
needed+=" $A/stage120/trained.npz $A/stage120/untrained.npz"
needed+=" $A/stage115b_autoencoder/trained.npz $A/stage115b_autoencoder/untrained.npz"
missing=$(remote "for f in $needed; do test -f \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
echo "inputs present; checks passed"
copy() {  # SOURCE DEST: copy unless DEST already matches; an existing different DEST stops the submission
    local here there
    here=$(sha256sum "$D/$1" | cut -c1-64)
    there=$(remote "sha256sum $R/$2 2> /dev/null || true" | cut -c1-64)
    if [ "$there" = "$here" ]; then echo "$2 already matches (${here:0:12})"; return; fi
    [ -z "$there" ] || { echo "$R/$2 exists and differs (${there:0:12} vs ${here:0:12})"; exit 1; }
    run remote "mkdir -p $(dirname "$R/$2")"
    run scp -q -o BatchMode=yes "$D/$1" "$HOST:$R/$2"
    if [ "${DRY:-0}" != 1 ]; then
        there=$(remote "sha256sum $R/$2" | cut -c1-64)
        [ "$there" = "$here" ] || { echo "checksum differs for $2"; exit 1; }
        echo "copied $2 (${here:0:12})"
    fi
}
for f in nuisance.py job.sh adni_audit.py; do
    copy "causal/stage125/$f" "stage125/$f"
done
run remote "mkdir -p $A/logs"
cmd="cd $REPO && bash $D/stage125/job.sh > $D/adni/logs/stage125.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 32 --cpu-core-limit 32 --cpu-memory-request 32G --cpu-memory-limit 64G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/fetch.sh" > "$S/fetch.log" 2>&1 &
    echo "submitted $JOB; fetch.sh is waiting in the background (log $S/fetch.log)"
fi
