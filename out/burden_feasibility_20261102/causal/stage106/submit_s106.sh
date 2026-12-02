#!/bin/bash
# Stage 106, ADNI's agreement curve and scanner audit (rules in HANDOFF section 6, written 1 Dec about 22:30 before any
# result). The user approved the CPU-only cluster job on 1 Dec about 22:15. It:
#   - checks, read-only, that the cluster has stage 90's eleven exports, the bank's manifest and stage 105's table,
#     whose sha256 must equal EXPECT (the hash stage 105's session reported after its copy); no stage 106 output yet;
#     a working runai login and no job of this name;
#   - copies adni_audit.py and job_s106.sh into the checkout's untracked stage106/ (checksums checked);
#   - submits one CPU-only job, burden-s106 (8 cores, no GPU).
# DRY=1 makes the checks and only prints the copy and submit commands.
#   EXPECT=<sha256> bash out/burden_feasibility_20261102/causal/stage106/submit_s106.sh
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s106
: "${EXPECT:?set EXPECT to the sha256 of adni/stage105/anchors.csv that the stage 105 session reported}"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }

exports=(c2/exports/adni_codebatch_predict1_c16_20k_s{42,1,2}.npz c/exports/adni_codebatch_predict1_c20_20k_s{42,1,2}.npz
    exports/adni_predict1_c24_20k.npz exports/adni_predict1_c24_20k_s1.npz
    c3/exports/adni_codebatch_predict1_c32_20k_s{42,1,2}.npz)
for f in "${exports[@]}"; do
    remote "test -f $R/adni/stage90/$f" || { echo "missing on the cluster: adni/stage90/$f"; exit 1; }
done
echo "stage 90's ${#exports[@]} exports are on the cluster"
remote "test -f $R/adni/bank_n4_64/manifest.csv" || { echo "the bank's manifest is missing"; exit 1; }
there=$(remote "sha256sum $R/adni/stage105/anchors.csv 2>/dev/null" | cut -c1-64 || true)
[ "$there" = "$EXPECT" ] || { echo "the cluster's anchors.csv is ${there:-missing}, not the reported ${EXPECT:0:12}"; exit 1; }
echo "stage 105's table is on the cluster (${EXPECT:0:12})"
remote "test ! -e $R/adni/stage106/audit.json" || { echo "stage 106 has already run on the cluster"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login)"; exit 1; }
if grep -q "$JOB" <<< "$jobs"; then
    echo "a job named $JOB already exists"
    exit 1
fi

run remote "mkdir -p $R/stage106 $R/adni/stage106 $R/adni/logs"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then
        here=$(sha256sum "$1" | cut -c1-64)
        there=$(remote "sha256sum $2" | cut -c1-64)
        [ "$here" = "$there" ] || { echo "checksum differs for $2"; exit 1; }
        echo "copied $(basename "$1") (${here:0:12})"
    fi
}
copy "$D/causal/stage106/adni_audit.py" "$R/stage106/adni_audit.py"
copy "$D/causal/stage106/job_s106.sh" "$R/stage106/job_s106.sh"
cmd="cd $REPO && bash $D/stage106/job_s106.sh > $D/adni/logs/stage106.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 16G --cpu-memory-limit 32G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\"" 2>&1 | sed 's/[^ ]*@[^ ]*/<user>/g'
