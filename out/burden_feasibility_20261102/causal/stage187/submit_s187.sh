#!/bin/bash
# Stage 187's six A100 training jobs (rules in causal/stage187/NOTES.md; the user said "ok let's do both", 11 Dec). Run
# on the PC. Read-only checks first: the cluster's warm.py and adni_width.py are stage 150's (hashes), the 512-unit
# models exist, no run or job of these names, a working runai login. Then it copies job_s187.sh (checksum checked)
# and submits burden-s187-ARM-sSEED. DRY=1 only checks.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage187
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
[ "$(remote "sha256sum $R/warm.py" | cut -c1-12)" = 69506dc92387 ] || { echo "the cluster's warm.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage90/adni_width.py" | cut -c1-12)" = 04369a9e05ec ] || { echo "adni_width.py changed"; exit 1; }
for s in 42 1 2; do
    remote "test -f $R/adni/runs/adni_n4_96_codebatch_predict1_c512_20k_j3_s$s/model.pt" || { echo "missing 512 s$s"; exit 1; }
    for run in adni_n4_96_codebatch_predict1_c64_20k_j0_s$s adni_n4_96_codebatch_predict1_c512_40k_j3_s$s; do
        remote "test ! -e $R/adni/runs/$run" || { echo "$run already exists"; exit 1; }
    done
done
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -q "burden-s187-" <<< "$jobs"; then echo "a burden-s187 job already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage187 $R/adni/stage187 $R/adni/logs"
run scp -q -o BatchMode=yes "$S/job_s187.sh" "$HOST:$R/stage187/job_s187.sh"
if [ "${DRY:-0}" != 1 ]; then
    [ "$(remote "sha256sum $R/stage187/job_s187.sh" | cut -c1-64)" = "$(sha256sum "$S/job_s187.sh" | cut -c1-64)" ] \
        || { echo "job_s187.sh copy differs"; exit 1; }
fi
for arm in noaug64 long512; do
    for s in 42 1 2; do
        name=burden-s187-$arm-s$s
        cmd="cd $REPO && bash $D/stage187/job_s187.sh $arm $s > $D/adni/logs/stage187_${arm}_s$s.log 2>&1"
        run remote "runai training standard submit $name --project nglazman \
            --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 \
            --gpu-devices-request 1 --cpu-core-request 16 --cpu-core-limit 32 \
            --cpu-memory-request 64G --cpu-memory-limit 128G \
            --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
    done
done
echo "submitted the six stage 187 jobs"
