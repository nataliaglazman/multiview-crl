#!/bin/bash
# Stage 120 (rules in HANDOFF section 6, written 4 Dec about 10:00, before any result): one Run:ai A100 job,
# burden-s120-ae64, with 32 CPU cores for the graph tests. Run on the PC with the user's OK for Run:ai. Read-only checks
# first:
#   - runai can list jobs (the login is current) and no job of this name exists;
#   - stage 120 has no output on the cluster yet;
#   - the bank's splits, stage 115b's blocks.json and causal-learn (vendor_b), the reference chart and its export, and
#     the tables compare.py reads are on the cluster;
#   - the cluster's compare.py (the follow-up's, read-only) is the PC's, and its modules are there.
# Then it copies train.py, job.sh and the figure's render.py into the cluster's stage120/ (checksums checked; an
# existing copy must already match), submits, and starts fetch.sh in the background. DRY=1 makes the checks and prints
# the rest.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage120
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
JOB=burden-s120-ae64
NAME=adni_codebatch_predict1_c20_20k_s42
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then
    echo "runai is not logged in on $HOST: $jobs"
    exit 1
fi
! grep -q "$JOB" <<< "$jobs" || { echo "a job named $JOB already exists"; exit 1; }
remote "test ! -e $A/stage120" || { echo "$A/stage120 already exists"; exit 1; }
needed=""
for split in train val test; do
    needed+=" $A/bank_n4_64/${split}_ids.npy $A/bank_n4_64/${split}_t1.npy $A/bank_n4_64/${split}_flair.npy"
done
needed+=" $A/bank_n4_64/manifest.csv $A/stage115/blocks.json $A/stage115/upenn_plasma.csv $A/stage115/mmse.csv"
needed+=" $A/stage90/c/exports/$NAME.npz $A/stage90/c/charts/${NAME}_u14.npz $A/stage105/anchors.csv"
needed+=" $A/stage112b/demographics.csv $A/stage112b/apoe.csv"
needed+=" $R/stage115/block_graph.py $R/stage115/biomarker_graph.py"
missing=$(remote "for f in $needed; do test -f \$f || echo \$f; done; test -d $A/stage115/vendor_b || echo vendor_b")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
remote "ls $R/stage105/adni_anchors.py $R/stage90/adni_anchors.py $R/adni_anchors.py 2> /dev/null | head -1" | grep -q . \
    || { echo "adni_anchors.py (compare.py's import) is not on the cluster's PYTHONPATH folders"; exit 1; }
here=$(sha256sum "$D/causal/stage115b_autoencoder/compare.py" | cut -c1-64)
there=$(remote "sha256sum $R/stage115b_autoencoder/compare.py" | cut -c1-64)
[ "$here" = "$there" ] || { echo "the cluster's compare.py differs from the PC's (${there:0:12} vs ${here:0:12})"; exit 1; }
echo "compare.py ${here:0:12} on both machines; checks passed"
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
copy causal/stage120/train.py stage120/train.py
copy causal/stage120/job.sh stage120/job.sh
copy causal/stage115b_autoencoder_images/render.py stage120/render.py
run remote "mkdir -p $A/logs"
cmd="cd $REPO && bash $D/stage120/job.sh > $D/adni/logs/stage120.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
    --cpu-core-request 32 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/fetch.sh" > "$S/fetch.log" 2>&1 &
    echo "submitted $JOB; fetch.sh is waiting in the background (log $S/fetch.log)"
fi
