#!/bin/bash
# Stage 175's Run:ai A100 job (rules in causal/stage175/NOTES.md; the user chose "a and b", 10 Dec). Run on the PC.
# Read-only checks first: the pinned modules, the tests on the PC, every input on the cluster, no adni/stage175 yet, a
# working runai login and no job of this name. Then it copies the code into the checkout's untracked stage175/
# (checksums checked), submits burden-s175 and starts wait_s175.sh. DRY=1 makes the checks and only prints.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s175
S=$D/causal/stage175
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
    echo "$(basename "$2") matches (${here:0:12})"
}
PINNED="adni_anchors.py:da8b2c4ebbc8 added_value.py:87aa5e98256d code_to_code.py:161ddf192cb7 own_parts.py:11daf0021267
    shared_measures.py:bc51d9a6b49d adni_confounding.py:d63605f56b51 biomarker_graph.py:b1cf8e46d59c
    adni_audit.py:c9dd99300fd3 nuisance.py:a40e0127a372 name_content.py:fcbf9d40fcc7 train_ae.py:d78e55d1917a
    measure_names.json:f77dc4947c20"
for pair in $PINNED; do
    IFS=: read -r f want <<< "$pair"
    [ "$(sha256sum "$S/$f" | cut -c1-12)" = "$want" ] || { echo "$f is not the pinned copy"; exit 1; }
done
PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=2 nice -n 10 \
    "${PY:-$HOME/miniconda3/envs/monai_env/bin/python}" -m unittest -q "$S/test_width.py" > /dev/null 2>&1 \
    || { echo "stage 175's tests fail on the PC"; exit 1; }
echo "the tests pass on the PC"
need="stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv"
for s in 42 1 2; do
    need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz stage157/ae96_u20_s$s/trained.npz"
    for w in 64 512; do need="$need stage150/c$w/exports/adni_n4_96_codebatch_predict1_c${w}_20k_j3_s$s.npz"; done
done
for key in t1 flair; do
    need="$need bank_n4_96/basis_$key.npz"
    for split in train val test; do need="$need bank_n4_96/${split}_$key.npy"; done
done
for split in train val test; do need="$need bank_n4_96/${split}_ids.npy"; done
for f in $need; do remote "test -e $R/adni/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }; done
echo "inputs are on the cluster"
remote "test -f $R/stage90/panel_check.py" || { echo "missing on the cluster: stage90/panel_check.py"; exit 1; }
remote "test ! -e $R/adni/stage175" || { echo "adni/stage175 already exists"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in: $jobs"; exit 1; fi
if grep -q "$JOB " <<< "$jobs"; then echo "a job named $JOB already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage175 $R/adni/stage175/logs $R/adni/logs"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then same "$1" "$2"; fi
}
for pair in $PINNED width.py: job_s175.sh:; do
    f=${pair%%:*}
    copy "$S/$f" "$R/stage175/$f"
done
cmd="cd $REPO && bash $D/stage175/job_s175.sh >> $D/adni/logs/stage175.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s175.sh" > "$S/wait.log" 2>&1 &
    echo "submitted $JOB; wait_s175.sh is watching in the background (log $S/wait.log)"
fi
