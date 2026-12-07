#!/bin/bash
# Stage 128 (rules in HANDOFF section 6, written 4 Dec about 15:30, before any result): one CPU-only Run:ai job,
# burden-s128-protocol (32 cores; no GPU, no training). Run on the PC with the user's OK for Run:ai. Read-only checks first:
#   - runai can list jobs (the login is current) and no job of this name exists;
#   - stage 128 has no output on the cluster yet;
#   - stage 112b's inputs (anchors, tables, manifest, bank, the picks' exports, twins and charts) and both
#     autoencoders' codes are on the cluster.
# Then it copies protocol_path.py, confounding_ae.py, job.sh and the committed adni_confounding.py, adni_anchors.py and
# adni_audit.py (pinned in this folder) into the cluster's stage128/ (checksums checked; an existing copy must already
# match), submits, and starts fetch.sh in the background. DRY=1 makes the checks and prints the rest.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage128
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
JOB=burden-s128-protocol
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then
    echo "runai is not logged in on $HOST: $jobs"
    exit 1
fi
! grep -q "$JOB" <<< "$jobs" || { echo "a job named $JOB already exists"; exit 1; }
remote "test ! -e $A/stage128" || { echo "$A/stage128 already exists"; exit 1; }
needed="$A/stage105/anchors.csv $A/stage112b/demographics.csv $A/stage112b/apoe.csv $A/bank_n4_64/manifest.csv"
for split in train val test; do
    needed+=" $A/bank_n4_64/${split}_ids.npy $A/bank_n4_64/${split}_t1.npy $A/bank_n4_64/${split}_flair.npy"
done
for pick in c2:16:2 c:20:42 c3:32:1; do
    IFS=: read -r folder units seed <<< "$pick"
    name=adni_codebatch_predict1_c${units}_20k_s$seed
    needed+=" $A/stage90/$folder/exports/$name.npz $A/stage112/floors/$name.npz"
done
needed+=" $A/stage90/c2/charts/adni_codebatch_predict1_c16_20k_s2_u11.npz"
needed+=" $A/stage90/c/charts/adni_codebatch_predict1_c20_20k_s42_u14.npz"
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
for f in protocol_path.py confounding_ae.py job.sh adni_confounding.py adni_anchors.py adni_audit.py; do
    copy "causal/stage128/$f" "stage128/$f"
done
run remote "mkdir -p $A/logs"
cmd="cd $REPO && bash $D/stage128/job.sh > $D/adni/logs/stage128.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 32 --cpu-core-limit 32 --cpu-memory-request 32G --cpu-memory-limit 64G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/fetch.sh" > "$S/fetch.log" 2>&1 &
    echo "submitted $JOB; fetch.sh is waiting in the background (log $S/fetch.log)"
fi
