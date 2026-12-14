#!/bin/bash
# Submits job_render.sh as one small CPU-only Run:ai job (burden-s144-images) and, when it ends, copies images.npz and
# summary.json back (three held-out subjects' slices: per-subject images, so run this only with the user's OK) and draws
# them with plot96.py into causal/stage144/render/out/. DRY=1 checks and prints only.
set -euo pipefail
cd "$(dirname "$0")/../../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage144/render
JOB=burden-s144-images
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
for f in stage144/ae96/models.pt stage144/ae96/training.json bank_n4_96/test_t1.npy bank_n4_96/test_flair.npy; do
    remote "test -f $R/adni/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }
done
remote "test -f $R/stage144/train_ae.py && test ! -e $R/adni/stage144/images" || { echo "train_ae.py missing or images/ exists"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -q "$JOB " <<< "$jobs"; then echo "a job named $JOB already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage144/render"
for f in render96.py job_render.sh; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage144/render/$f"
done
cmd="cd $REPO && bash $D/stage144/render/job_render.sh > $D/adni/logs/stage144_images.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman --image aicregistry:5000/nglazman:multiview-crl \
    --run-as-user --large-shm --cpu-core-request 8 --cpu-core-limit 8 --cpu-memory-request 16G --cpu-memory-limit 32G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
[ "${DRY:-0}" = 1 ] && exit 0
for i in $(seq 1 60); do  # up to an hour
    sleep 60
    last=$(remote "tail -n 1 $R/adni/logs/stage144_images.log 2> /dev/null")
    case "$last" in *" DONE"*) break ;; esac
    if remote "grep -qE 'Traceback|^missing' $R/adni/logs/stage144_images.log 2> /dev/null"; then echo "the job failed"; exit 1; fi
done
remote "grep -q '^ok: ' $R/adni/stage144/images/images_check.txt" || { echo "the job did not check images.npz"; exit 1; }
mkdir -p "$S/out"
scp -q -o BatchMode=yes "$HOST:$R/adni/stage144/images/images.npz" "$HOST:$R/adni/stage144/images/summary.json" "$S/out/"
PYTHONPATH=$D:. "${PY:-$HOME/miniconda3/envs/monai_env/bin/python}" "$S/plot96.py" "$S/out" --prefix ae96
echo "images in $S/out"
