#!/bin/bash
# Stage 186 CPU-only job (rules in causal/stage186/NOTES.md; the user said "ok let's do both", 11 Dec). Run on the PC.
# Read-only checks first: the pinned modules, the tests on the PC, every input on the cluster, no
# adni/stage186/score.json yet, a working runai login and no job of this name. Then it copies the code into the
# checkout's untracked stage186/ (checksums checked), submits burden-s186 and starts wait_s186.sh. DRY=1 only checks.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s186
S=$D/causal/stage186
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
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
    shared_measures.py:bc51d9a6b49d adni_audit.py:c9dd99300fd3 nuisance.py:a40e0127a372 measure_names.json:f77dc4947c20"
for pair in $PINNED; do
    IFS=: read -r f want <<< "$pair"
    [ "$(sha256sum "$S/$f" | cut -c1-12)" = "$want" ] || { echo "$f is not the pinned copy"; exit 1; }
done
PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=2 nice -n 10 \
    "${PY:-$HOME/miniconda3/envs/monai_env/bin/python}" -m unittest -q "$S/test_edge.py" > /dev/null 2>&1 \
    || { echo "stage 177's tests fail on the PC"; exit 1; }
echo "the tests pass on the PC"
need="stage105/anchors.csv bank_n4_64/manifest.csv stage112b/demographics.csv stage112b/apoe.csv"
need="$need stage115/upenn_plasma.csv stage115/mmse.csv stage120/trained.npz stage148/ae64_s1/trained.npz"
need="$need stage148/ae64_s2/trained.npz stage146/tables/diagnosis.csv stage115b_autoencoder/trained.npz"
need="$need stage138/freesurfer.csv stage173/tables/UCD_WMH_07Dec2026.csv stage173/tables/DTIROI_MEAN_10Dec2026.csv"
need="$need stage173/tables/UCBERKELEY_AMY_6MM_10Dec2026.csv stage173/tables/VITALS_10Dec2026.csv"
need="$need stage173/tables/MODHACH_10Dec2026.csv stage173/tables/MEDHIST_10Dec2026.csv"
for s in 42 1 2; do
    need="$need stage131/exports/adni_codebatch_predict1_c20_20k_s$s.npz"
    need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"
    need="$need stage157/ae96_u20_s$s/trained.npz stage157/ae192_u20_s$s/trained.npz"
    for w in 64 512; do
        need="$need stage150/c$w/exports/adni_n4_96_codebatch_predict1_c${w}_20k_j3_s$s.npz"
        need="$need stage175/ae96_u${w}_s$s/trained.npz"
    done
done
for bank in bank_n4_64 bank_n4_96; do
    for key in t1 flair; do
        need="$need $bank/basis_$key.npz"
        for split in train val test; do need="$need $bank/${split}_$key.npy"; done
    done
    for split in train val test; do need="$need $bank/${split}_ids.npy"; done
done
for f in $need; do remote "test -e $R/adni/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }; done
echo "inputs are on the cluster ($(remote "ls $R/adni/stage157/exports | wc -l") 1 mm contrastive exports)"
remote "test -f $R/stage90/panel_check.py" || { echo "missing on the cluster: stage90/panel_check.py"; exit 1; }
remote "test ! -e $R/adni/stage186/score.json" || { echo "adni/stage186/score.json already exists"; exit 1; }
remote "grep -q \"self.design_train = \" $R/stage90/panel_check.py && grep -q \"self.kernels\[g\] = \" $R/stage90/panel_check.py" || { echo "stage90/panel_check.py lacks the LooKernel attributes K prime uses"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in: $jobs"; exit 1; fi
if grep -q "$JOB " <<< "$jobs"; then echo "a job named $JOB already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage186 $R/adni/stage186/logs $R/adni/logs"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then same "$1" "$2"; fi
}
for pair in $PINNED diagnosis.py: new_labels.py: both_views.py: swap_tests.py: verify.py: width.py: recross.py: suppression.py: edge.py: exposure.json: labels_2mm.npz: job_s186.sh:; do
    f=${pair%%:*}
    copy "$S/$f" "$R/stage186/$f"
done
cmd="cd $REPO && bash $D/stage186/job_s186.sh > $D/adni/logs/stage186.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s186.sh" > "$S/wait.log" 2>&1 &
    echo "submitted $JOB; wait_s186.sh is watching in the background (log $S/wait.log)"
fi
