#!/bin/bash
# Stage 157 step 4's three-seed rerun (10 Dec amendment 3; the user: "Ok let's do it", 11 Dec, and "Yes", 12 Dec).
# submit_s157d.sh (7572d9ae0769) with: all three 1 mm seeds required (seed 42's sha256 as wait_s157c.sh recorded it),
# the output folder adni/stage157/step4_3seeds, job_s157e.sh, the jobs burden-s157-step4r and -step4rd, wait_s157e.sh.
# Stage 157 step 4's two CPU-only jobs (rules in stage 157's notes).
# Run on the PC. Nothing per subject is copied: the jobs read the exports, the banks, the autoencoders and the tables
# where they are on the cluster. Read-only checks first: the pinned modules, the replicas' sources, the tests on the PC,
# every input on the cluster (the 1 mm exports' sha256 as wait_s157c.sh recorded them), no adni/stage157/step4 yet, a
# working runai login and no job of these names. Then it copies the code into the checkout's untracked stage157/
# (checksums checked), submits burden-s157-step4 (core) and burden-s157-step4d (described), and starts wait_s157d.sh.
# DRY=1 makes the checks and only prints the copies and the submissions.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage157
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
PINNED="adni_anchors.py:da8b2c4ebbc8 added_value.py:87aa5e98256d code_to_code.py:161ddf192cb7 name_content.py:fcbf9d40fcc7
    own_parts.py:11daf0021267 shared_measures.py:bc51d9a6b49d adni_confounding.py:d63605f56b51
    biomarker_graph.py:b1cf8e46d59c adni_audit.py:c9dd99300fd3 nuisance.py:a40e0127a372 leftover_tests.py:51b4f2e4ca55
    more_labels.py:d340517cffae swap_tests.py:e37c6a4771c6 both_views.py:e936a4107855 high_res.py:4c9401e5ba55
    score_codes.py:e70cf6334aaa stage131_summary.py:2187f0d05af6 measure_names.json:f77dc4947c20"
for pair in $PINNED; do
    IFS=: read -r f want <<< "$pair"
    [ "$(sha256sum "$S/$f" | cut -c1-12)" = "$want" ] || { echo "$f is not the pinned copy"; exit 1; }
done
for pair in stage131/out/score.json:a7bcc39df518 stage144/score.json:122f48c2d2cb; do
    IFS=: read -r f want <<< "$pair"  # the replicas' sources
    [ "$(sha256sum "$D/causal/$f" | cut -c1-12)" = "$want" ] || { echo "causal/$f changed"; exit 1; }
done
PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    nice -n 10 "${PY:-$HOME/miniconda3/envs/monai_env/bin/python}" -m unittest -q "$S/test_compare157.py" > /dev/null 2>&1 \
    || { echo "step 4's tests fail on the PC"; exit 1; }
echo "the tests pass on the PC"
need="stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv stage112b/demographics.csv"
need="$need stage112b/apoe.csv stage115/upenn_plasma.csv stage115/mmse.csv stage144/ae96/trained.npz"
for t in adas cdr csf demographics diagnosis faq gds moca neurobat tau_pet; do need="$need stage146/tables/$t.csv"; done
for s in 42 1 2; do
    need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"
    need="$need stage157/ae96_u20_s$s/trained.npz stage157/ae192_u20_s$s/trained.npz"
done
for bank in bank_n4_96 bank_n4_192; do
    for key in t1 flair; do
        need="$need $bank/basis_$key.npz"
        for split in train val test; do need="$need $bank/${split}_$key.npy"; done
    done
    for split in train val test; do need="$need $bank/${split}_ids.npy"; done
done
for f in $need; do remote "test -e $R/adni/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }; done
n1=0
for pair in 1:20271d2dbd85 2:6b5c8d7e350d 42:c7ad31f66026; do
    IFS=: read -r s want <<< "$pair"
    f=$R/adni/stage157/exports/adni_n4_192_codebatch_predict1_c20_20k_j6_s$s.npz
    if remote "test -e $f"; then
        if [ -n "$want" ]; then expect "$f" "$want"; else echo "seed $s's export is there"; fi
        n1=$((n1 + 1))
    fi
done
[ "$n1" -eq 3 ] || { echo "not all three 1 mm seeds are exported"; exit 1; }
echo "inputs are on the cluster ($n1 1 mm seeds)"
expect "$R/adni/stage105/anchors.csv" 9b483b2b54c1
expect "$R/adni/stage115/upenn_plasma.csv" 97cbdc819ff1
expect "$R/adni/stage115/mmse.csv" 448f5fd81875
expect "$R/adni/stage138/freesurfer.csv" c121d1fd11f4
expect "$R/stage109/adni_twonn.py" 89f2e18cba47
for f in stage90/panel_check.py stage90/pool_check.py; do
    remote "test -f $R/$f" || { echo "missing on the cluster: $f"; exit 1; }
    echo "$f is $(remote "sha256sum $R/$f" | cut -c1-12)"
done
remote "test -e $R/adni/stage157/step4/score.json" || { echo "the provisional reading is missing"; exit 1; }
remote "test ! -e $R/adni/stage157/step4_3seeds" || { echo "adni/stage157/step4_3seeds already exists"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in: $jobs"; exit 1; fi
for job in burden-s157-step4r burden-s157-step4rd; do
    if grep -q "$job " <<< "$jobs"; then echo "a job named $job already exists"; exit 1; fi
done
echo "checks passed"
run remote "mkdir -p $R/stage157 $R/adni/stage157/step4_3seeds $R/adni/logs"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then same "$1" "$2"; fi
}
for pair in $PINNED compare157.py: job_s157e.sh:; do
    f=${pair%%:*}
    copy "$S/$f" "$R/stage157/$f"
done
for part in core described; do
    job=burden-s157-step4r; [ "$part" = described ] && job=burden-s157-step4rd
    cmd="cd $REPO && bash $D/stage157/job_s157e.sh $part > $D/adni/logs/stage157e_$part.log 2>&1"
    run remote "runai training standard submit $job --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
        --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
done
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s157e.sh" > "$S/wait_s157e.log" 2>&1 &
    echo $! > "$S/wait_s157e.pid"
    echo "submitted burden-s157-step4r and burden-s157-step4rd; wait_s157e.sh is watching (PID $(cat "$S/wait_s157e.pid"), log $S/wait_s157e.log)"
fi
