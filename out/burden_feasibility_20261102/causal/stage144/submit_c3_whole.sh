#!/bin/bash
# CPU-only C3 rerun: preserves Stage 144's existing score and writes c3_whole.json separately.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s144-c3
S=$D/causal/stage144
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() {
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 does not match $1"; exit 1; }
    echo "$(basename "$2") matches (${here:0:12})"
}

need="stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv stage120/trained.npz"
need="$need stage144/ae96/trained.npz"
for seed in 42 1 2; do
    need="$need stage131/exports/adni_codebatch_predict1_c20_20k_s$seed.npz"
    need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$seed.npz"
done
for bank in bank_n4_64 bank_n4_96; do
    for key in t1 flair; do
        need="$need $bank/basis_$key.npz"
        for split in train val test; do need="$need $bank/${split}_$key.npy"; done
    done
    for split in train val test; do need="$need $bank/${split}_ids.npy"; done
done
for f in $need; do
    remote "test -e $R/adni/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }
done
for f in adni_anchors.py added_value.py code_to_code.py name_content.py own_parts.py shared_measures.py \
    adni_confounding.py biomarker_graph.py adni_audit.py nuisance.py; do
    same "$S/$f" "$R/stage144/$f"
done
remote "test ! -e $R/adni/stage144/c3_whole.json && test ! -e $R/adni/logs/stage144_c3_whole.log" \
    || { echo "the C3 output or log already exists; refusing to overwrite"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then
    echo "runai is not logged in on $HOST: $jobs"
    exit 1
fi
if grep -q "$JOB " <<< "$jobs"; then
    echo "a job named $JOB already exists"
    exit 1
fi
echo "inputs and pinned modules checked"
run remote "mkdir -p $R/stage144 $R/adni/logs"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then same "$1" "$2"; fi
}
copy "$S/high_res.py" "$R/stage144/high_res_whole.py"
copy "$S/job_c3_whole.sh" "$R/stage144/job_c3_whole.sh"
cmd="cd $REPO && bash $D/stage144/job_c3_whole.sh > $D/adni/logs/stage144_c3_whole.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_c3_whole.sh" > "$S/wait_c3_whole.log" 2>&1 &
    echo "submitted $JOB; wait_c3_whole.sh is watching the aggregate output"
fi
