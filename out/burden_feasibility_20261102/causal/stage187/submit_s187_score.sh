#!/bin/bash
# Stage 187's CPU-only scoring job (rules in causal/stage187/NOTES.md; the user said "ok let's do both", 11 Dec, and
# "Yes", 12 Dec). Run on the PC. Read-only checks first: the pinned modules, the tests on the PC, every input on the
# cluster (the six retrained exports and DONE markers, the run logs, stage 186's exposure files by hash), stage 185's
# score.json (the replica's source) unchanged, no adni/stage187/score.json yet, a working runai login and no job of this
# name. Then it copies the code into the checkout's untracked stage187/ (checksums checked), submits burden-s187-score and
# starts wait_s187_score.sh (PID in wait_score.pid). DRY=1 only checks.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s187-score
S=$D/causal/stage187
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
PINNED="adni_anchors.py:da8b2c4ebbc8 added_value.py:87aa5e98256d code_to_code.py:161ddf192cb7
    biomarker_graph.py:b1cf8e46d59c leftover_tests.py:51b4f2e4ca55 more_labels.py:d340517cffae
    adni_confounding.py:d63605f56b51 name_content.py:fcbf9d40fcc7 own_parts.py:11daf0021267
    shared_measures.py:bc51d9a6b49d adni_audit.py:c9dd99300fd3 nuisance.py:a40e0127a372 measure_names.json:f77dc4947c20
    diagnosis.py:f8d68219d7dd new_labels.py:44c450facc6a both_views.py:e936a4107855 swap_tests.py:e37c6a4771c6
    verify.py:2a21e3adeca0 width.py:ffd8cc89842d recross.py:857090ee660a edge.py:ceebdb3a5878
    memorisation.py:ae0cecd5ed06"
for pair in $PINNED; do
    IFS=: read -r f want <<< "$pair"
    [ "$(sha256sum "$S/$f" | cut -c1-12)" = "$want" ] || { echo "$f is not the pinned copy"; exit 1; }
done
[ "$(sha256sum "$D/causal/stage185/score.json" | cut -c1-12)" = 8e861257974f ] || { echo "stage 185's score.json changed"; exit 1; }
PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 10 \
    "${PY:-$HOME/miniconda3/envs/monai_env/bin/python}" -m unittest -q "$S/test_retrain.py" > /dev/null 2>&1 \
    || { echo "stage 187's tests fail on the PC"; exit 1; }
echo "the tests pass on the PC"
need="stage105/anchors.csv bank_n4_64/manifest.csv stage112b/demographics.csv stage112b/apoe.csv"
need="$need stage115/upenn_plasma.csv stage115/mmse.csv stage138/freesurfer.csv"
for s in 42 1 2; do
    need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz stage157/ae96_u20_s$s/trained.npz"
    for w in 64 512; do
        need="$need stage150/c$w/exports/adni_n4_96_codebatch_predict1_c${w}_20k_j3_s$s.npz"
        need="$need stage175/ae96_u${w}_s$s/trained.npz logs/adni_n4_96_codebatch_predict1_c${w}_20k_j3_s$s.log"
    done
    need="$need stage187/noaug64/DONE_s$s stage187/noaug64/exports/adni_n4_96_codebatch_predict1_c64_20k_j0_s$s.npz"
    need="$need stage187/long512/DONE_s$s stage187/long512/exports/adni_n4_96_codebatch_predict1_c512_40k_j3_s$s.npz"
    need="$need logs/adni_n4_96_codebatch_predict1_c64_20k_j0_s$s.log logs/adni_n4_96_codebatch_predict1_c512_40k_j3_s$s.log"
done
for key in t1 flair; do
    need="$need bank_n4_96/basis_$key.npz"
    for split in train val test; do need="$need bank_n4_96/${split}_$key.npy"; done
done
for split in train val test; do need="$need bank_n4_96/${split}_ids.npy"; done
for f in $need; do remote "test -e $R/adni/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }; done
echo "inputs are on the cluster"
expect "$R/stage186/exposure.json" 35b8031fe796
expect "$R/stage186/labels_2mm.npz" 7699896b3de7
remote "test -f $R/stage90/panel_check.py" || { echo "missing on the cluster: stage90/panel_check.py"; exit 1; }
remote "grep -q \"self.design_train = \" $R/stage90/panel_check.py && grep -q \"self.kernels\[g\] = \" $R/stage90/panel_check.py" \
    || { echo "stage90/panel_check.py lacks the LooKernel attributes K prime uses"; exit 1; }
remote "test ! -e $R/adni/stage187/score.json" || { echo "adni/stage187/score.json already exists"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in: $jobs"; exit 1; fi
if grep -q "$JOB " <<< "$jobs"; then echo "a job named $JOB already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage187 $R/adni/stage187/logs $R/adni/logs"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then same "$1" "$2"; fi
}
for pair in $PINNED retrain.py: job_s187_score.sh:; do
    f=${pair%%:*}
    copy "$S/$f" "$R/stage187/$f"
done
cmd="cd $REPO && bash $D/stage187/job_s187_score.sh > $D/adni/logs/stage187_score.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s187_score.sh" > "$S/wait_score.log" 2>&1 &
    echo $! > "$S/wait_score.pid"
    echo "submitted $JOB; wait_s187_score.sh is watching (PID $(cat "$S/wait_score.pid"), log $S/wait_score.log)"
fi
