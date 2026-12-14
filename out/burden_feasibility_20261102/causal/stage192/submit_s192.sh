#!/bin/bash
# Stage 192's CPU-only job (rules in causal/stage192/NOTES.md; the user said "Let's do 1 and 2", 12 Dec). Run on the PC.
# Read-only checks first: stage 192's tests pass on the PC; the cluster's stage177/ and stage181/ modules are the PC's
# (sha256); every input is on the cluster, the three 1 mm exports with stage 157's checksums; no adni/stage192 or
# stage192/ yet; a working runai login and no job of this name. Then it copies job_s192.sh into the checkout's untracked
# stage192/ (checksum checked), submits burden-s192 and starts wait_s192.sh (PID in wait.pid). DRY=1 only checks.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s192
S=$D/causal/stage192
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
}
(cd "$S" && OMP_NUM_THREADS=2 "$PY" -m unittest -q test_read192 > /dev/null 2>&1) \
    || { echo "stage 192's tests fail on the PC"; exit 1; }
echo "the tests pass on the PC"
MODS="diagnosis new_labels adni_anchors added_value code_to_code name_content own_parts shared_measures adni_confounding
    biomarker_graph adni_audit nuisance both_views swap_tests leftover_tests more_labels"
for f in verify $MODS; do same "$D/causal/stage177/$f.py" "$R/stage177/$f.py"; done
same "$D/causal/stage177/measure_names.json" "$R/stage177/measure_names.json"
for f in recross verify width $MODS; do same "$D/causal/stage181/$f.py" "$R/stage181/$f.py"; done
same "$D/causal/stage181/measure_names.json" "$R/stage181/measure_names.json"
echo "the cluster's stage177/ and stage181/ modules are the PC's"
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
for pair in 42:c7ad31f66026 1:20271d2dbd85 2:6b5c8d7e350d; do
    IFS=: read -r s want <<< "$pair"
    f=$R/adni/stage157/exports/adni_n4_192_codebatch_predict1_c20_20k_j6_s$s.npz
    got=$(remote "sha256sum $f" | cut -c1-12)
    [ "$got" = "$want" ] || { echo "seed $s's 1 mm export is ${got:-missing}, not $want"; exit 1; }
done
echo "inputs are on the cluster (the three 1 mm exports match stage 157's checksums)"
remote "grep -q \"self.design_train = \" $R/stage90/panel_check.py && grep -q \"self.kernels\[g\] = \" $R/stage90/panel_check.py" \
    || { echo "stage90/panel_check.py lacks the LooKernel attributes K prime uses"; exit 1; }
remote "test ! -e $R/adni/stage192 && test ! -e $R/stage192" || { echo "adni/stage192 or stage192/ already exists"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in: $jobs"; exit 1; fi
if grep -q "$JOB " <<< "$jobs"; then echo "a job named $JOB already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage192 $R/adni/stage192 $R/adni/logs"
run scp -q -o BatchMode=yes "$S/job_s192.sh" "$HOST:$R/stage192/job_s192.sh"
if [ "${DRY:-0}" != 1 ]; then same "$S/job_s192.sh" "$R/stage192/job_s192.sh"; echo "job_s192.sh copied"; fi
cmd="cd $REPO && bash $D/stage192/job_s192.sh > $D/adni/logs/stage192.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s192.sh" > "$S/wait.log" 2>&1 &
    echo $! > "$S/wait.pid"
    echo "submitted $JOB; wait_s192.sh (PID $(cat "$S/wait.pid")) is watching (log $S/wait.log)"
fi
