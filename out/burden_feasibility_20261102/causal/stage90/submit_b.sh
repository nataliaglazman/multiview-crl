#!/bin/bash
# Stage 90 B (rules in HANDOFF section 6), run on the PC with the user's OK (given 30 Nov: export and charts both on the
# cluster). It first makes read-only checks on the cluster:
#   - both runs have finished;
#   - the tracked warm.py and code_audit.py have what the export calls;
#   - there is no stage 90 output yet, and no job of this name.
# It then copies job_b.sh and the PC's adni_width.py, chart_check.py, panel_check.py and pool_check.py into the
# checkout's untracked stage90/ folder (checksums checked). Last, it submits one A100 job, burden-s90-b: export, charts
# and scores, no training. DRY=1 makes the checks and only prints the copy and submit commands.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s90-b
FILES="adni_width.py chart_check.py panel_check.py pool_check.py causal/stage90/job_b.sh"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
for run in adni_predict1_c24_20k adni_predict1_c24_20k_s1; do
    remote "grep -qE '^(TEST|DONE)' $R/adni/logs/$run.log && test -f $R/adni/runs/$run/model.pt" \
        || { echo "$run: no finished run on the cluster"; exit 1; }
done
remote "grep -q 'def recalibrated_pool' $R/warm.py && grep -q 'real=False' $R/warm.py && grep -q 'def load_run' $R/code_audit.py" \
    || { echo "the cluster's warm.py or code_audit.py lacks what the export calls"; exit 1; }
remote "test ! -e $R/adni/stage90" || { echo "$R/adni/stage90 already exists"; exit 1; }
if remote "runai training standard list --project nglazman 2> /dev/null | grep -q '$JOB'"; then
    echo "a job named $JOB already exists"
    exit 1
fi
run remote "mkdir -p $R/stage90"
for f in $FILES; do
    run scp -q -o BatchMode=yes "$D/$f" "$HOST:$R/stage90/$(basename "$f")"
    if [ "${DRY:-0}" != 1 ]; then
        here=$(sha256sum "$D/$f" | cut -c1-64)
        there=$(remote "sha256sum $R/stage90/$(basename "$f")" | cut -c1-64)
        [ "$here" = "$there" ] || { echo "checksum differs for $f"; exit 1; }
        echo "copied $f (${here:0:12})"
    fi
done
cmd="cd $REPO && bash $D/stage90/job_b.sh > $D/adni/logs/stage90_b.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
