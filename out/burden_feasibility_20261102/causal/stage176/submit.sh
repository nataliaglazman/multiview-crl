#!/bin/bash
# Stage 176 (rules in causal/stage176/NOTES.md, written 10 Dec about 18:15, before any result; route amended about
# 18:30): three Run:ai jobs, burden-s176-s42, -s1 and -s2, one per seed, on any GPU type (no --node-type: every A100
# was taken and the job needs about 5 GB), 8 cores and 32 GB requested. The last to finish runs the maps.
# Run on the PC with the user's OK.
# Read-only checks first: the tests on the PC, runai's login and no job of that name, the cluster's pinned modules
# (stage 157's train_ae.py, stage 115's loader and what it imports), every input, and no stage 176 output yet. Then it
# copies decode.py and job.sh (checksums checked), submits, and starts wait.sh in the background.
# DRY=1 makes the checks and prints the rest.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage176
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
O=$A/stage176
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
SEEDS="42 1 2"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
pinned() { # PATH HASH12, on the cluster
    local there
    there=$(remote "sha256sum $1 2> /dev/null" | cut -c1-12)
    [ "$there" = "$2" ] || { echo "$1 is ${there:-missing}, not $2"; exit 1; }
    echo "$(basename "$1") is $2"
}
"$PY" -m unittest -q "$S/test_decode.py" > /dev/null 2>&1 || { echo "test_decode.py fails on the PC"; exit 1; }
echo "the tests pass on the PC"
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in: $jobs"; exit 1; fi
for seed in $SEEDS; do
    ! grep -q "burden-s176-s$seed " <<< "$jobs" || { echo "a job named burden-s176-s$seed already exists"; exit 1; }
done
pinned "$R/stage157/train_ae.py" d78e55d1917a
pinned "$R/stage115/biomarker_graph.py" de7ba2556383
pinned "$R/stage112b/adni_confounding.py" d63605f56b51
pinned "$R/stage105/adni_anchors.py" 29e4d4fc482b
needed="$A/bank_n4_96/manifest.csv $A/stage105/anchors.csv $A/stage112b/demographics.csv $A/stage112b/apoe.csv"
needed+=" $A/stage115/upenn_plasma.csv $A/stage115/mmse.csv"
for split in train val test; do
    needed+=" $A/bank_n4_96/${split}_ids.npy $A/bank_n4_96/${split}_t1.npy $A/bank_n4_96/${split}_flair.npy"
done
for seed in 42 1 2; do
    needed+=" $A/stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$seed.npz"
    needed+=" $A/stage157/ae96_u20_s$seed/trained.npz $A/stage157/ae96_u20_s$seed/models.pt"
done
missing=$(remote "for f in $needed; do test -s \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
remote "! ls $O/score.json $O/decoders/*/training.json 2> /dev/null | grep -q ." \
    || { echo "a stage 176 output already exists on the cluster"; exit 1; }
echo "inputs present; no stage 176 output yet; checks passed"
copy() { # LOCAL REMOTE: copy unless REMOTE already matches; an existing different REMOTE stops the submission
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2 2> /dev/null || true" | cut -c1-64)
    if [ "$there" = "$here" ]; then echo "$(basename "$2") already matches (${here:0:12})"; return; fi
    [ -z "$there" ] || { echo "$2 exists and differs (${there:0:12} vs ${here:0:12})"; exit 1; }
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then
        there=$(remote "sha256sum $2" | cut -c1-64)
        [ "$there" = "$here" ] || { echo "checksum differs for $2"; exit 1; }
        echo "copied $(basename "$2") (${here:0:12})"
    fi
}
run remote "mkdir -p $R/stage176 $O/logs $A/logs"
for f in decode.py job.sh; do copy "$S/$f" "$R/stage176/$f"; done
# >> so that a restarted pod appends to the job's log
for seed in $SEEDS; do
    run remote "runai training standard submit burden-s176-s$seed --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --gpu-devices-request 1 \
        --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 32G --cpu-memory-limit 64G \
        --host-path path=/nfs,mount=/nfs,readwrite \
        --command -- bash -c \"cd $REPO && bash $D/stage176/job.sh $seed >> $D/adni/logs/stage176_s$seed.log 2>&1\""
done
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait.sh" > "$S/wait.log" 2>&1 &
    echo "submitted burden-s176-s{${SEEDS// /,}}; wait.sh is watching in the background (log $S/wait.log)"
fi
