#!/bin/bash
# Stage 148's A100 job (rules in HANDOFF section 6, written 7 Dec about 13:35, amended 13:38, before any result). Run on
# the PC with the user's OK. Nothing per subject is copied: the job reads the exports, the bank, the autoencoders and the
# tables (stage 146's copies) where they are on the cluster. Read-only checks first: the pinned modules, the tests on the PC, every input on the
# cluster, no adni/stage148 or stage148/ yet, a working runai login and no job of this name. Then it copies the
# code into the checkout's untracked stage148/ (checksums checked), submits one CPU-only job, burden-s148, and
# starts wait_s148.sh. DRY=1 makes the checks and only prints the copies and the submission.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s148
S=$D/causal/stage148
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
    name_content.py:fcbf9d40fcc7 more_labels.py:d340517cffae leftover_tests.py:51b4f2e4ca55; do
    IFS=: read -r f want <<< "$pair"
    [ "$(sha256sum "$S/$f" | cut -c1-12)" = "$want" ] || { echo "$f is not the pinned copy"; exit 1; }
done
for pair in stage143:7914ee0252bc stage147:edaaff4976cd; do  # the replicas' sources
    IFS=: read -r d want <<< "$pair"
    [ "$(sha256sum "$D/causal/$d/score.json" | cut -c1-12)" = "$want" ] || { echo "causal/$d/score.json changed"; exit 1; }
done
PYTHONPATH=$D:out/regional_pilot_20261028/shim:. "${PY:-$HOME/miniconda3/envs/monai_env/bin/python}" -m unittest -q \
    "$S/test_swap_tests.py" > /dev/null 2>&1 || { echo "stage 148's tests fail on the PC"; exit 1; }
echo "the tests pass on the PC"
need="stage105/anchors.csv bank_n4_64/manifest.csv stage112b/demographics.csv stage112b/apoe.csv"
need="$need stage115/upenn_plasma.csv stage115/mmse.csv stage120/trained.npz stage115b_autoencoder/trained.npz"
for seed in 42 1 2; do need="$need stage131/exports/adni_codebatch_predict1_c20_20k_s$seed.npz"; done
for seed in 1 2; do need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$seed.npz"; done
for t in diagnosis cdr adas faq moca neurobat gds csf tau_pet demographics; do need="$need stage146/tables/$t.csv"; done
for key in t1 flair; do for split in train val test; do need="$need bank_n4_64/${split}_$key.npy"; done; done
for split in train val test; do need="$need bank_n4_64/${split}_ids.npy"; done
for f in $need; do remote "test -e $R/adni/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }; done
remote "test ! -e $R/adni/stage148 && test ! -e $R/stage148" || { echo "adni/stage148 or stage148/ already exists"; exit 1; }
echo "inputs are on the cluster"
expect "$R/adni/stage105/anchors.csv" 9b483b2b54c1
expect "$R/adni/stage115/upenn_plasma.csv" 97cbdc819ff1
expect "$R/adni/stage115/mmse.csv" 448f5fd81875
expect "$R/stage120/train.py" aca825732bfd
for f in stage90/panel_check.py stage90/pool_check.py; do  # as stages 134-140 read them
    remote "test -f $R/$f" || { echo "missing on the cluster: $f"; exit 1; }
    echo "$f is $(remote "sha256sum $R/$f" | cut -c1-12)"
done
remote "test -d $REPO/eval/causal" || { echo "the cluster checkout lacks eval/causal"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in: $jobs"; exit 1; fi
if grep -q "$JOB " <<< "$jobs"; then echo "a job named $JOB already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage148 $R/adni/stage148 $R/adni/logs"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then same "$1" "$2"; fi
}
for f in swap_tests.py leftover_tests.py more_labels.py name_content.py adni_anchors.py adni_confounding.py \
    biomarker_graph.py added_value.py code_to_code.py own_parts.py shared_measures.py adni_audit.py nuisance.py \
    job_s148.sh; do
    copy "$S/$f" "$R/stage148/$f"
done
cmd="cd $REPO && bash $D/stage148/job_s148.sh > $D/adni/logs/stage148.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
    --cpu-core-request 32 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s148.sh" > "$S/wait.log" 2>&1 &
    echo "submitted $JOB; wait_s148.sh is watching in the background (log $S/wait.log)"
fi
