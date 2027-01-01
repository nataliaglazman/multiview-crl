#!/usr/bin/env bash
# When the GPU job of one seed has finished, submit its CPU reading once, then fetch the group results. Usage: wait_why.sh SEED
set -uo pipefail
cd "$(dirname "$0")"
seed=${1:?seed}; R=/nfs/home/nglazman/crl-2/multiview-crl; D=out/burden_feasibility_20261102; O=$R/$D/adni/stage402/why/s$seed
r() { ssh -n -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "$@"; }
mkdir -p "s$seed"
until r "test -f $O/gpu.json && grep -q 'DONE collect' $O/collect.log"; do
    r "tail -n 1 $O/collect.log | cut -c1-300" || true
    if r "runai training standard list --project nglazman | grep 'burden-why402-s$seed ' | grep -qE 'Failed|Stopped|Suspended'"; then echo "collect job ended early"; exit 1; fi
    sleep 30
done
r "cat $O/gpu.json" > "s$seed/gpu.json" && echo "$(date) fetched gpu.json"
jobs=$(r "runai training standard list --project nglazman") || exit 1
if ! grep -q "burden-why402-s$seed-read " <<<"$jobs"; then
    r "mkdir $O/read_submission && runai training standard submit burden-why402-s$seed-read --project nglazman --image aicregistry:5000/nglazman:multiview-crl \
        --run-as-user --large-shm --exclude-node h1 --exclude-node h2 --exclude-node h3 --cpu-core-request 8 --cpu-core-limit 16 \
        --cpu-memory-request 32G --cpu-memory-limit 64G --backoff-limit 6 --host-path path=/nfs,mount=/nfs,readwrite --command -- \
        bash -c 'cd $R && bash $D/stage402/why/job_read.sh $seed'" || exit 1
fi
until r "test -f $O/DONE_read"; do
    r "tail -n 1 $O/read.log 2>/dev/null | cut -c1-300" || true
    sleep 30
done
for f in read.json by_measure.csv; do
    r "cat $O/$f" > "s$seed/$f.partial" && ! grep -qE '[0-9]{3}_S_[0-9]{3,5}' "s$seed/$f.partial" && mv "s$seed/$f.partial" "s$seed/$f"
done
echo "$(date) fetched read.json"
