#!/bin/bash
# Stage 283 (rules in causal/stage283/NOTES.md): waits for the training jobs on CREATE, polling every 10 minutes, then
# copies the finished runs and every log of this stage back (the names are new on both machines; submit.sh checked) and
# scores them (score283.py bundle, then read). It ends when no s283 job is left in the queue: a run that did not
# finish is named by the scoring, never scored. It only reads on CREATE.
#   bash causal/stage283/wait.sh
# Stage 279's wait.sh with the names changed.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage283
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
CM=/run/user/$(id -u)/cm-create
R=/scratch/users/k24058220/crl-2/multiview-crl/$D
P='ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_s283*_abl_codebatch_predict1_c*_20k_a100_s*'
remote() { ssh -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=60 -o ControlPath="$CM" create "$1"; }
mkdir -p "$S/logs"
while true; do
    queue=$(remote "squeue -u \$USER -h -o '%j %T %M' | grep '^s283' | tr '\n' ';'") || { echo "$(date +%H:%M) CREATE not reached"; sleep 600; continue; }
    done_n=$(remote "cd $R/logs && for f in $P.log; do [ -f \"\$f\" ] && tail -c 300 \"\$f\" | tr -d '\0' | tail -1; done | grep -cx DONE")
    errors=$(remote "cd $R/logs && cat $P.log 2> /dev/null | tr -d '\0' | grep -c Traceback")
    echo "$(date +%H:%M) ${done_n:-0} runs DONE; ${errors:-0} tracebacks; queue: ${queue:-empty}"
    [ -z "$queue" ] && break
    sleep "${EVERY:-600}"
done
echo "$(date +%H:%M) copying the logs and the finished runs back"
remote "cd $R && tar cf - logs/stage283_*.out \$(for f in logs/$P.log; do n=\$(basename \$f .log); tail -c 300 \$f | tr -d '\0' | tail -1 | grep -qx DONE && echo \$f runs/\$n; [ -f \$f ] && echo \$f; done | sort -u)" \
    | tar xf - -C "$D" --keep-old-files || echo "NOTE: some files were already here and were kept"
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" "$S/score283.py" bundle 2>&1 | tail -5
"$PY" "$S/score283.py" read --workers "${WORKERS:-6}" | tee "$S/read.log" | tail -30
echo "$(date +%H:%M) stage 283 scored"
