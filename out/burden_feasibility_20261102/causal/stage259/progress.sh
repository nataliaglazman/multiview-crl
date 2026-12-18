#!/bin/bash
# Stage 259: a look at progress while the jobs run (not the rule's reading; it decides nothing). Fetches every block's
# report.json (the trainer's evaluations, written every 2,000 steps; a few KB each) from the cluster into
# causal/stage259/progress/reports, then progress.py prints the burden reading per seed since stage 250's end and
# writes progress/progress.txt, progress.csv and progress.png. One ssh call; nothing on the cluster is changed.
#   bash causal/stage259/progress.sh
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage259
HOST=${HOST:-aicheadnode}
R=${R:-/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102}
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_n20k_abl_codebatch_predict1_c8_20k_a100
mkdir -p "$S/progress/reports"
ssh -o BatchMode=yes -o ConnectTimeout=30 "$HOST" "cd $R/runs && tar cf - ${P}_to*k_s*/report.json 2> /dev/null" |
    tar xf - -C "$S/progress/reports" || echo "note: the fetch did not come back whole; the table uses what is there"
"${PY:-$HOME/miniconda3/envs/monai_env/bin/python}" "$S/progress.py" | tee "$S/progress/progress.txt"
