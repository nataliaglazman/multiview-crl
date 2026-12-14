#!/bin/bash
# Stage 179's ADNI smoke (rules in causal/stage179/NOTES.md): one Run:ai A100 job, burden-s179-smoke, with the user's
# OK (11 Dec: "sure", to building stage 179 and submitting its smoke). Read-only checks first:
#   - stage 179's parcel_warm.py is the recorded file (2086f2359961: stage 172's with one guard removed); test.txt shows
#     that diff, the trainer tests passing, and only the removed guard's own test failing;
#   - runai is logged in and no burden-s179 job exists; no stage 179 smoke output exists on the cluster;
#   - the cluster's warm.py is the recipe's, with reference/flags.txt; stage145/crop_warm.py there is the PC's; every
#     tracked .py under models/, training/, data/, utils/ and batch_price.py is the same on both machines; the 2 mm
#     bank's arrays and stage 156's parcels (GEO16) are there.
# Then it copies parcel_warm.py and job_smoke.sh into the untracked stage179/ folder (checksums checked), submits,
# and starts wait_smoke.sh, which copies back only the job's log (after a subject-ID check). DRY=1: checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage179
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
WARM_SHA=69506dc923872e8d2d40646a5eb041ed1a19ff5a1449106d24663c2f247743cd
TRAINER_SHA=2086f2359961
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
[ "$(sha256sum $S/parcel_warm.py | cut -c1-12)" = "$TRAINER_SHA" ] || { echo "stage 179's parcel_warm.py is not the recorded file"; exit 1; }
grep -q "^ONE GUARD REMOVED $TRAINER_SHA" "$S/test.txt" || { echo "test.txt does not show the one-guard diff"; exit 1; }
[ "$(grep -c '^OK' "$S/test.txt")" = 2 ] || { echo "test_parcel_warm and test_dense have not both passed"; exit 1; }
[ "$(grep -c '^ERROR: ' "$S/test.txt")" = 1 ] && grep -q '^ERROR: test_parcel_batches_refuse_real_banks' "$S/test.txt" \
    && [ "$(grep -c '^FAIL: ' "$S/test.txt")" = 0 ] || { echo "a test other than the removed guard's fails"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman --limit 200 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then
    echo "runai is not logged in on $HOST (run runai login there)"
    exit 1
fi
! grep -q "burden-s179" <<< "$jobs" || { echo "a burden-s179 job already exists"; exit 1; }
remote "test ! -e $A/stage179/smoke/run_s42" || { echo "a stage 179 smoke run already exists on the cluster"; exit 1; }
there=$(remote "sha256sum $R/warm.py" | cut -c1-64)
[ "$there" = "$WARM_SHA" ] || { echo "the cluster's warm.py is not the recipe's (${there:0:12})"; exit 1; }
remote "test -f $R/reference/flags.txt" || { echo "reference/flags.txt is missing on the cluster"; exit 1; }
[ "$(sha256sum $D/causal/stage145/crop_warm.py | cut -c1-64)" = "$(remote "sha256sum $R/stage145/crop_warm.py" | cut -c1-64)" ] \
    || { echo "the cluster's stage145/crop_warm.py is not the PC's"; exit 1; }
missing=$(remote "for s in train val; do for v in t1 flair; do for x in '' _res; do \
    test -s $A/bank_n4_96/\${s}_\${v}\$x.npy || echo \${s}_\${v}\$x; done; done; done")
[ -z "$missing" ] || { echo "the 2 mm bank lacks on the cluster: $missing"; exit 1; }
remote "unzip -l $A/stage156/work/parcels.npz | grep -q ' GEO16.npy'" || { echo "stage 156's parcels lack GEO16"; exit 1; }
files=$(git ls-files 'models/*.py' 'training/*.py' 'data/*.py' 'utils/*.py' | tr '\n' ' ')
files="$files $D/batch_price.py"
here=$(sha256sum $files)
there=$(remote "cd $REPO && sha256sum $files 2>&1" || true)
[ "$here" = "$there" ] || { echo "the code parcel_warm.py imports differs between the machines"; diff <(echo "$here") <(echo "$there") | head; exit 1; }
echo "warm.py ${WARM_SHA:0:12}, stage145/crop_warm.py and $(wc -w <<< "$files") code files equal on both machines; the bank and GEO16 are there; checks passed"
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
copy "$S/parcel_warm.py" stage179/parcel_warm.py
copy "$S/job_smoke.sh" stage179/job_smoke.sh
cmd="cd $REPO && bash $D/stage179/job_smoke.sh > $D/logs/stage179_smoke.log 2>&1"
run remote "runai training standard submit burden-s179-smoke --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
    --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 32G --cpu-memory-limit 64G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_smoke.sh" > "$S/wait_smoke.log" 2>&1 &
    echo "submitted burden-s179-smoke; wait_smoke.sh is watching (log $S/wait_smoke.log)"
fi
