#!/bin/bash
# Stage 154's CPU-only job (rules in HANDOFF section 6, written 7 Dec about 22:45, before any result). Run on the PC with
# the user's OK, after stage 148's job has ended. Nothing per subject is copied: the job reads the exports, the bank,
# the autoencoders (stage 148's two new 64^3 seeds among them) and the tables where they are on the cluster. Read-only
# checks first: the pinned modules, the replicas' sources, the tests on the PC, stage 148 finished, every input on the
# cluster, no adni/stage154 or stage154/ yet, a working runai login and no job of this name. Then it copies the code
# into the checkout's untracked stage154/ (checksums checked), submits one CPU-only job, burden-s154, and starts
# wait_s154.sh. DRY=1 makes the checks and only prints the copies and the submission.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s154
S=$D/causal/stage154
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
expect() { # REMOTE HASH12
    local there
    there=$(remote "sha256sum $1" | cut -c1-12)
    [ "$there" = "$2" ] || { echo "$1 is $there, not $2"; exit 1; }
    echo "$(basename "$1") is $2"
}
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
    echo "$(basename "$2") matches (${here:0:12})"
}
for pair in adni_anchors.py:da8b2c4ebbc8 adni_confounding.py:d63605f56b51 biomarker_graph.py:b1cf8e46d59c \
    added_value.py:87aa5e98256d code_to_code.py:161ddf192cb7 own_parts.py:11daf0021267 \
    shared_measures.py:bc51d9a6b49d adni_audit.py:c9dd99300fd3 nuisance.py:a40e0127a372 \
    name_content.py:fcbf9d40fcc7 more_labels.py:d340517cffae leftover_tests.py:51b4f2e4ca55 \
    swap_tests.py:e37c6a4771c6; do
    IFS=: read -r f want <<< "$pair"
    [ "$(sha256sum "$S/$f" | cut -c1-12)" = "$want" ] || { echo "$f is not the pinned copy"; exit 1; }
done
for pair in stage141/synthetic.json:5c4280b0ab76 stage141/score.json:0f8d89b8ab7b stage143/score.json:7914ee0252bc; do
    IFS=: read -r f want <<< "$pair"  # the replicas' sources
    [ "$(sha256sum "$D/causal/$f" | cut -c1-12)" = "$want" ] || { echo "causal/$f changed"; exit 1; }
done
PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    nice -n 10 "${PY:-$HOME/miniconda3/envs/monai_env/bin/python}" -m unittest -q "$S/test_both_views.py" > /dev/null 2>&1 \
    || { echo "stage 154's tests fail on the PC"; exit 1; }
echo "the tests pass on the PC"
remote "tail -n 1 $R/adni/logs/stage148.log 2> /dev/null" | grep -q ' DONE' \
    || { echo "stage 148's job has not finished (its log does not end with DONE)"; exit 1; }
need="stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv stage112b/demographics.csv"
need="$need stage112b/apoe.csv stage115/upenn_plasma.csv stage115/mmse.csv"
need="$need stage120/trained.npz stage115b_autoencoder/trained.npz stage148/ae64_s1/trained.npz"
need="$need stage148/ae64_s2/trained.npz stage148/score.json"
for seed in 42 1 2; do need="$need stage131/exports/adni_codebatch_predict1_c20_20k_s$seed.npz"; done
for key in t1 flair; do
    need="$need bank_n4_64/basis_$key.npz"
    for split in train val test; do need="$need bank_n4_64/${split}_$key.npy"; done
done
for split in train val test; do need="$need bank_n4_64/${split}_ids.npy"; done
for f in $need; do remote "test -e $R/adni/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }; done
remote "test ! -e $R/adni/stage154 && test ! -e $R/stage154" || { echo "adni/stage154 or stage154/ already exists"; exit 1; }
echo "inputs are on the cluster"
expect "$R/adni/stage105/anchors.csv" 9b483b2b54c1
expect "$R/adni/stage115/upenn_plasma.csv" 97cbdc819ff1
expect "$R/adni/stage115/mmse.csv" 448f5fd81875
expect "$R/adni/stage138/freesurfer.csv" c121d1fd11f4
for f in stage90/panel_check.py stage90/pool_check.py; do  # as stages 134-148 read them
    remote "test -f $R/$f" || { echo "missing on the cluster: $f"; exit 1; }
    echo "$f is $(remote "sha256sum $R/$f" | cut -c1-12)"
done
remote "test -d $REPO/eval/causal" || { echo "the cluster checkout lacks eval/causal"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in: $jobs"; exit 1; fi
if grep -q "$JOB " <<< "$jobs"; then echo "a job named $JOB already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage154 $R/adni/stage154 $R/adni/logs"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then same "$1" "$2"; fi
}
for f in both_views.py swap_tests.py leftover_tests.py more_labels.py name_content.py adni_anchors.py \
    adni_confounding.py biomarker_graph.py added_value.py code_to_code.py own_parts.py shared_measures.py adni_audit.py \
    nuisance.py measure_names.json job_s154.sh; do
    copy "$S/$f" "$R/stage154/$f"
done
cmd="cd $REPO && bash $D/stage154/job_s154.sh > $D/adni/logs/stage154.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s154.sh" > "$S/wait.log" 2>&1 &
    echo "submitted $JOB; wait_s154.sh is watching in the background (log $S/wait.log)"
fi
