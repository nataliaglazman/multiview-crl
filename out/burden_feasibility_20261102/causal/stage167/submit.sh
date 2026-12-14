#!/bin/bash
# Stage 167 synthetic training (rules in HANDOFF section 6, written 9 Dec about 10:40): ten Run:ai A100 jobs,
# burden-s167-a-sSEED (40,000 steps) and burden-s167-b-sSEED (40,000 steps, --parcel-batches), seeds 166-170. Run on
# the PC only with the user's OK. Read-only checks first:
#   - the tests passed (test.txt), the parity check passed and both arms' smoke runs finished (smoke/parity.txt,
#     smoke.log, smoke_a.log);
#   - the run names are new on both machines; runai is logged in and no burden-s167 job exists;
#   - the cluster's warm.py is the recipe's (69506dc9...) with reference/flags.txt and a runai_warm.sh that takes WARM
#     and THREADS; stage145/crop_warm.py there is the PC's; the main bank is there; every tracked .py under models/,
#     training/, data/, utils/ and batch_price.py is the same on both machines.
# Then it copies parcel_warm.py, stage 151's parcels (as geo_parcels151.npz) and job.sh into the untracked stage167/
# folder (checksums checked), submits, and starts wait.sh. DRY=1 makes the checks and prints the rest.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage167
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
SEEDS="166 167 168 169 170"
NEW='ssl_geo16(pb)?_restail_t104_causal_nofield_fixedpos_codebatch_c8x16_40k_a100_s1(6[6-9]|70)(\.log)?$'
WARM_SHA=69506dc923872e8d2d40646a5eb041ed1a19ff5a1449106d24663c2f247743cd
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
[ "$(grep -c '^OK' "$S/test.txt")" = 2 ] || { echo "the tests have not all passed ($S/test.txt)"; exit 1; }
grep -q "^PARITY PASSES" "$S/smoke/parity.txt" || { echo "the parity check has not passed"; exit 1; }
grep -q "SMOKE DONE" "$S/smoke.log" || { echo "arm B's smoke run has not finished"; exit 1; }
grep -q "SMOKE A DONE" "$S/smoke_a.log" || { echo "arm A's smoke run has not finished"; exit 1; }
! ls "$D/runs" "$D/logs" | grep -qE "$NEW" || { echo "a stage 167 run or log already exists on the PC"; exit 1; }
remote "cd $R && ! ls runs logs | grep -qE '$NEW'" || { echo "a stage 167 run or log already exists on the cluster"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then
    echo "runai is not logged in on $HOST (run runai login there): $jobs"
    exit 1
fi
! grep -q "burden-s167" <<< "$jobs" || { echo "a burden-s167 job already exists"; exit 1; }
there=$(remote "sha256sum $R/warm.py" | cut -c1-64)
[ "$there" = "$WARM_SHA" ] || { echo "the cluster's warm.py is not the recipe's (${there:0:12})"; exit 1; }
remote "test -f $R/reference/flags.txt" || { echo "reference/flags.txt is missing on the cluster"; exit 1; }
remote "grep -q 'WARM=\${WARM:-warm.py}' $R/runai_warm.sh && grep -q THREADS $R/runai_warm.sh" \
    || { echo "the cluster's runai_warm.sh does not take WARM and THREADS"; exit 1; }
[ "$(sha256sum $D/causal/stage145/crop_warm.py | cut -c1-64)" = "$(remote "sha256sum $R/stage145/crop_warm.py" | cut -c1-64)" ] \
    || { echo "the cluster's stage145/crop_warm.py is not the PC's"; exit 1; }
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
    echo "the code parcel_warm.py imports differs between the machines:"
    diff <(echo "$here") <(echo "$there") | head -20
    exit 1
fi
echo "warm.py ${WARM_SHA:0:12}, stage145/crop_warm.py and $(wc -w <<< "$files") code files equal on both machines; checks passed"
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
copy "$S/parcel_warm.py" stage167/parcel_warm.py
copy "$D/causal/stage151/parcels.npz" stage167/geo_parcels151.npz
copy "$S/job.sh" stage167/job.sh
for arm in a b; do
    for seed in $SEEDS; do
        cmd="cd $REPO && bash $D/stage167/job.sh $arm $seed > $D/logs/stage167_${arm}_s$seed.log 2>&1"
        run remote "runai training standard submit burden-s167-$arm-s$seed --project nglazman \
            --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
            --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 32G --cpu-memory-limit 64G \
            --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
    done
done
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait.sh" > "$S/wait.log" 2>&1 &
    echo "submitted burden-s167-{a,b}-s{166..170}; wait.sh is watching in the background (log $S/wait.log)"
fi
