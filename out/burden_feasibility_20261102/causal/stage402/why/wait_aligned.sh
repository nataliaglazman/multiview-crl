#!/usr/bin/env bash
# When the GPU job of one seed has finished, submit the aligned-scan reading (CPU) once and fetch its group results.
# Usage: wait_aligned.sh SEED
set -uo pipefail
cd "$(dirname "$0")"
seed=${1:?seed}; R=/nfs/home/nglazman/crl-2/multiview-crl; D=out/burden_feasibility_20261102; W=$R/$D/adni/stage402/why; O=$W/aligned_s$seed
r() { ssh -n -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "$@"; }
mkdir -p "aligned_s$seed"
until r "test -f $W/s$seed/gpu.json && test -f $W/s$seed/features.npz"; do sleep 30; done
jobs=$(r "runai training standard list --project nglazman") || exit 1
if ! grep -q "burden-why402-aligned-s$seed " <<<"$jobs"; then
    r "mkdir -p $O && mkdir $O/submission && runai training standard submit burden-why402-aligned-s$seed --project nglazman --image aicregistry:5000/nglazman:multiview-crl \
        --run-as-user --large-shm --exclude-node h1 --exclude-node h2 --exclude-node h3 --cpu-core-request 8 --cpu-core-limit 16 \
        --cpu-memory-request 48G --cpu-memory-limit 96G --backoff-limit 6 --host-path path=/nfs,mount=/nfs,readwrite --command -- \
        bash -c 'cd $R && bash $D/stage402/why/job_aligned.sh $seed'" || exit 1
    echo "$(date) submitted"
fi
until r "test -f $O/DONE"; do
    r "tail -n 1 $O/aligned.log 2>/dev/null | cut -c1-300" || true
    if r "grep -q FAILED $O/aligned.log 2>/dev/null"; then echo "$(date) failed"; r "tail -n 25 $O/aligned.log | cut -c1-300"; exit 1; fi
    sleep 30
done
for f in aligned.json by_measure.csv; do
    r "cat $O/$f" > "aligned_s$seed/$f.partial" && ! grep -qE '[0-9]{3}_S_[0-9]{3,5}' "aligned_s$seed/$f.partial" && mv "aligned_s$seed/$f.partial" "aligned_s$seed/$f"
done
echo "$(date) fetched aligned.json"
