#!/bin/bash
# Stage 145 C (rules in HANDOFF section 6, written before any run): one Run:ai A100 job, burden-s145-crops, training
# crop_warm.py at seeds 81-85 side by side. Run on the PC only with the user's OK for Run:ai. Read-only checks first:
#   - the run names are new on both machines;
#   - runai can list jobs (the login is current) and no job named burden-s145-crops exists;
#   - the cluster's tracked warm.py is the recipe's (sha256 69506dc9...), with reference/flags.txt beside it, and its
#     runai_warm.sh takes WARM and THREADS;
#   - the main bank is there with its residuals and lesion cells;
#   - every tracked .py file under models/, training/, data/ and utils/, and batch_price.py, is the same on both
#     machines, so the cluster runs the code the PC's tests and smoke run ran.
# Then it copies crop_warm.py, crop_masks.npz and job.sh into the untracked stage145/ folder beside the tracked
# warm.py (checksums checked; an existing copy must already match), submits, and starts wait.sh in the background.
# DRY=1 makes the checks and prints the rest.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage145
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s145-crops
NEW='ssl_crop4_restail_t104_causal_nofield_fixedpos_codebatch_c8x4_20k_a100_s8[1-5](\.log)?$'
WARM_SHA=69506dc923872e8d2d40646a5eb041ed1a19ff5a1449106d24663c2f247743cd
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
! ls "$D/runs" "$D/logs" | grep -qE "$NEW" || { echo "a stage 145 C run or log already exists on the PC"; exit 1; }
remote "cd $R && ! ls runs logs | grep -qE '$NEW'" || { echo "a stage 145 C run or log already exists on the cluster"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then
    echo "runai is not logged in on $HOST: $jobs"
    exit 1
fi
! grep -q "$JOB" <<< "$jobs" || { echo "a job named $JOB already exists"; exit 1; }
there=$(remote "sha256sum $R/warm.py" | cut -c1-64)
[ "$there" = "$WARM_SHA" ] || { echo "the cluster's tracked warm.py is not the recipe's (${there:0:12})"; exit 1; }
remote "test -f $R/reference/flags.txt" || { echo "reference/flags.txt is missing beside the cluster's warm.py"; exit 1; }
remote "grep -q 'WARM=\${WARM:-warm.py}' $R/runai_warm.sh" || { echo "the cluster's runai_warm.sh does not take WARM"; exit 1; }
remote "grep -q 'THREADS' $R/runai_warm.sh" || { echo "the cluster's runai_warm.sh takes no THREADS"; exit 1; }
missing=$(remote "for s in train test; do for v in t1_04 flair; do for x in '' _res; do \
    test -f $R/bank_causal_nofield_fixedpos/\${s}_\${v}\$x.npy || echo \${s}_\${v}\$x; done; done; \
    for k in zc vox; do test -f $R/bank_causal_nofield_fixedpos/\${s}_\$k.npy || echo \${s}_\$k; done; done; \
    test -f $R/bank_causal_nofield_fixedpos/train_cells.npy || echo train_cells")
[ -z "$missing" ] || { echo "the main bank lacks on the cluster: $missing"; exit 1; }
files=$(git ls-files 'models/*.py' 'training/*.py' 'data/*.py' 'utils/*.py' | tr '\n' ' ')
files="$files $D/batch_price.py"
here=$(sha256sum $files)
there=$(remote "cd $REPO && sha256sum $files 2>&1" || true)
if [ "$here" != "$there" ]; then
    echo "the code crop_warm.py imports differs between the machines:"
    diff <(echo "$here") <(echo "$there") | head -20
    exit 1
fi
echo "tracked warm.py ${WARM_SHA:0:12}; $(wc -w <<< "$files") code files equal on both machines; checks passed"
copy() {  # SOURCE DEST: copy unless DEST already matches; an existing different DEST stops the submission
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $R/$2 2> /dev/null || true" | cut -c1-64)
    if [ "$there" = "$here" ]; then echo "$2 already matches (${here:0:12})"; return; fi
    [ -z "$there" ] || { echo "$R/$2 exists and differs (${there:0:12} vs ${here:0:12})"; exit 1; }
    run remote "mkdir -p $(dirname "$R/$2")"
    run scp -q -o BatchMode=yes "$1" "$HOST:$R/$2"
    if [ "${DRY:-0}" != 1 ]; then
        there=$(remote "sha256sum $R/$2" | cut -c1-64)
        [ "$there" = "$here" ] || { echo "checksum differs for $2"; exit 1; }
        echo "copied $2 (${here:0:12})"
    fi
}
copy "$S/crop_warm.py" stage145/crop_warm.py
copy "$S/crop_masks.npz" stage145/crop_masks.npz
copy "$S/job.sh" stage145/job.sh
cmd="cd $REPO && bash $D/stage145/job.sh 81 82 83 84 85 > $D/logs/stage145_crops.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait.sh" > "$S/wait.log" 2>&1 &
    echo "submitted $JOB; wait.sh is watching in the background (log $S/wait.log)"
fi
