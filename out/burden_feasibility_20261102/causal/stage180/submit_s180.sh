#!/bin/bash
# Stage 180's Run:ai A100 job (rules in causal/stage180/NOTES.md; the user said "Yes, build and run", 11 Dec). Run on
# the PC. Read-only checks first: the pinned modules, the tests on the PC, every input on the cluster (the 1 mm bank,
# stage 157's 1 mm codes, stage 175's 2 mm codes, the 2 mm image bank, the tables), the cluster's panel_check, no
# adni/stage180 yet, a working runai login and no job of this name. Then it copies the code into the checkout's
# untracked stage180/ (checksums checked), submits burden-s180 and starts wait_s180.sh (its PID in
# causal/stage180/wait.pid). DRY=1 makes the checks and only prints.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s180
S=$D/causal/stage180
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
    measure_names.json:f77dc4947c20 v3_reference.json:a265b6a0933c"
for pair in $PINNED; do
    IFS=: read -r f want <<< "$pair"
    [ "$(sha256sum "$S/$f" | cut -c1-12)" = "$want" ] || { echo "$f is not the pinned copy"; exit 1; }
done
PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=2 nice -n 10 \
    "${PY:-$HOME/miniconda3/envs/monai_env/bin/python}" -m unittest -q "$S/test_wide1mm.py" > /dev/null 2>&1 \
    || { echo "stage 180's tests fail on the PC"; exit 1; }
echo "the tests pass on the PC"
need="stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv"
for s in 1 2; do need="$need stage157/exports/adni_n4_192_codebatch_predict1_c20_20k_j6_s$s.npz"; done
for s in 42 1 2; do
    need="$need stage157/ae192_u20_s$s/trained.npz stage157/ae96_u20_s$s/trained.npz stage175/ae96_u64_s$s/trained.npz"
    need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"
    need="$need stage150/c64/exports/adni_n4_96_codebatch_predict1_c64_20k_j3_s$s.npz"
done
for key in t1 flair; do
    need="$need bank_n4_96/basis_$key.npz"
    for split in train val test; do need="$need bank_n4_96/${split}_$key.npy bank_n4_192/${split}_$key.npy"; done
done
for split in train val test; do need="$need bank_n4_96/${split}_ids.npy bank_n4_192/${split}_ids.npy"; done
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
echo "inputs are on the cluster"
panel=$(remote "sha256sum $R/stage90/panel_check.py" | cut -c1-12)
[ "$panel" = 92e7c6423f08 ] || { echo "the cluster's stage90/panel_check.py is $panel, not 92e7c6423f08"; exit 1; }
remote "test ! -e $R/adni/stage180" || { echo "adni/stage180 already exists"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in: $jobs"; exit 1; fi
if grep -q "$JOB " <<< "$jobs"; then echo "a job named $JOB already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage180 $R/adni/stage180/logs $R/adni/logs"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then same "$1" "$2"; fi
}
for pair in $PINNED wide1mm.py: job_s180.sh:; do
    f=${pair%%:*}
    copy "$S/$f" "$R/stage180/$f"
done
cmd="cd $REPO && bash $D/stage180/job_s180.sh >> $D/adni/logs/stage180.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s180.sh" > "$S/wait.log" 2>&1 &
    echo $! > "$S/wait.pid"
    echo "submitted $JOB; wait_s180.sh is watching in the background (PID $(cat "$S/wait.pid"), log $S/wait.log)"
fi
