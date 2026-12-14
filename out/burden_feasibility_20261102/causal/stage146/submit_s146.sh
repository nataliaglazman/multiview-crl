#!/bin/bash
# Stage 146's CPU job (rules in HANDOFF section 6, written 7 Dec about 12:49, before any result). Run on
# the PC with the user's OK, which also covers copying the user's ten ADNI tables (per subject) from
# ~/projects/siemens/data_adni to the cluster's adni/stage146/tables/, where they stay. Read-only checks first: the pinned modules, the tests on the PC, every input on the
# cluster, no adni/stage146 or stage146/ yet, a working runai login and no job of this name. Then it copies the
# code into the checkout's untracked stage146/ (checksums checked), submits one CPU-only job, burden-s146, and
# starts wait_s146.sh. DRY=1 makes the checks and only prints the copies and the submission.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s146
S=$D/causal/stage146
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
    name_content.py:fcbf9d40fcc7; do
    IFS=: read -r f want <<< "$pair"
    [ "$(sha256sum "$S/$f" | cut -c1-12)" = "$want" ] || { echo "$f is not the pinned copy"; exit 1; }
done
[ "$(sha256sum "$D/causal/stage142/score.json" | cut -c1-12)" = 4604af7a1248 ] \
    || { echo "causal/stage142/score.json changed (the replica's source)"; exit 1; }
PYTHONPATH=$D:out/regional_pilot_20261028/shim:. "${PY:-$HOME/miniconda3/envs/monai_env/bin/python}" -m unittest -q \
    "$S/test_more_labels.py" > /dev/null 2>&1 || { echo "stage 146's tests fail on the PC"; exit 1; }
echo "the tests pass on the PC"
need="stage105/anchors.csv bank_n4_64/manifest.csv stage112b/demographics.csv stage112b/apoe.csv"
need="$need stage115/upenn_plasma.csv stage115/mmse.csv stage120/trained.npz stage115b_autoencoder/trained.npz"
for seed in 42 1 2; do need="$need stage131/exports/adni_codebatch_predict1_c20_20k_s$seed.npz"; done
for f in $need; do remote "test -e $R/adni/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }; done
remote "test ! -e $R/adni/stage146 && test ! -e $R/stage146" || { echo "adni/stage146 or stage146/ already exists"; exit 1; }
echo "inputs are on the cluster"
expect "$R/adni/stage105/anchors.csv" 9b483b2b54c1
expect "$R/adni/stage115/upenn_plasma.csv" 97cbdc819ff1
expect "$R/adni/stage115/mmse.csv" 448f5fd81875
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
run remote "mkdir -p $R/stage146 $R/adni/stage146 $R/adni/logs"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then same "$1" "$2"; fi
}
for f in more_labels.py name_content.py adni_anchors.py adni_confounding.py biomarker_graph.py added_value.py \
    code_to_code.py own_parts.py shared_measures.py adni_audit.py nuisance.py job_s146.sh; do
    copy "$S/$f" "$R/stage146/$f"
done
T=$HOME/projects/siemens/data_adni
run remote "mkdir -p $R/adni/stage146/tables"
for pair in "diagnosis.csv:diagnosis.csv" "ARC Builder Jan 16 2026 (3).csv:cdr.csv" "adas.csv:adas.csv" \
    "ARC Builder FAQ Jan 16 2026.csv:faq.csv" "moca.csv:moca.csv" "neurobat.csv:neurobat.csv" \
    "GDSCALE Jan 16 2026.csv:gds.csv" "csf.csv:csf.csv" "tau_pet.csv:tau_pet.csv" "demographics.csv:demographics.csv"; do
    IFS=: read -r src dst <<< "$pair"  # the user's tables, per subject: they stay on the cluster
    copy "$T/$src" "$R/adni/stage146/tables/$dst"
done
cmd="cd $REPO && bash $D/stage146/job_s146.sh > $D/adni/logs/stage146.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s146.sh" > "$S/wait.log" 2>&1 &
    echo "submitted $JOB; wait_s146.sh is watching in the background (log $S/wait.log)"
fi
