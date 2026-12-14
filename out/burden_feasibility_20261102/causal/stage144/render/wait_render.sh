#!/bin/bash
# Waits for burden-s144-images (polls every minute, up to 90 minutes) until its log says DONE or shows a traceback; then,
# if the job checked images.npz, copies images.npz and summary.json back (three held-out subjects' slices: the user said
# "yes" on 7 Dec) and draws them with plot96.py into causal/stage144/render/out/.
set -uo pipefail
cd "$(dirname "$0")/../../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
S=$D/causal/stage144/render
LOG=adni/logs/stage144_images.log
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
for i in $(seq 1 90); do
    last=$(remote "tail -n 1 $R/$LOG 2> /dev/null")
    echo "$(date +%H:%M) ${last:0:80}" | grep -vE '[0-9]{3}_S_[0-9]{3,5}'
    case "$last" in *" DONE"*) break ;; esac
    if remote "grep -qE 'Traceback|^missing|holds' $R/$LOG 2> /dev/null"; then echo "the job failed"; remote "tail -n 5 $R/$LOG"; exit 1; fi
    sleep 60
done
remote "grep -q '^ok: ' $R/adni/stage144/images/images_check.txt" || { echo "the job did not check images.npz"; exit 1; }
n=$(remote "grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/stage144/images/summary.json")
[ "$n" = 0 ] || { echo "summary.json holds something shaped like a subject ID"; exit 1; }
mkdir -p "$S/out"
scp -q -o BatchMode=yes "$HOST:$R/adni/stage144/images/images.npz" "$HOST:$R/adni/stage144/images/summary.json" "$S/out/" \
    && echo "copied images.npz and summary.json"
PYTHONPATH=$D:. /home/ng24/miniconda3/envs/monai_env/bin/python "$S/plot96.py" "$S/out" --prefix ae96
