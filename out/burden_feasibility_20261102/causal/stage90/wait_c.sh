#!/bin/bash
# Stage 90 C: waits for burden-s90-c on the cluster (polls every 10 minutes), then copies back its aggregate reports
# (c.txt, final_c.json, chart and score JSONs, the analysis logs and the three training logs) into causal/stage90/c/.
# The runs, exports and chart codes stay on the cluster.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
OUT=$D/causal/stage90/c
P=adni_codebatch_predict1_c20_20k
mkdir -p "$OUT/logs"
while true; do
    last=$(ssh -o BatchMode=yes "$HOST" "tail -1 $R/adni/logs/stage90_c.log 2> /dev/null")
    phase=$(ssh -o BatchMode=yes "$HOST" "runai training standard describe burden-s90-c --project nglazman 2> /dev/null | awk '/^Phase:/{print \$2}'")
    echo "$(date +%H:%M) phase ${phase:-?}: ${last:-no log yet}"
    case "$last" in *"stage 90 C DONE"*) break ;; esac
    case "$phase" in Failed | Succeeded | Completed | Error) break ;; esac
    sleep 600
done
scp -q -o BatchMode=yes "$HOST:$R/adni/logs/stage90_c.log" "$HOST:$R/adni/logs/${P}_s*.log" "$OUT/logs/"
scp -q -o BatchMode=yes "$HOST:$R/adni/stage90/c/logs/*" "$OUT/logs/" 2> /dev/null
scp -q -o BatchMode=yes "$HOST:$R/adni/stage90/c/chart_*.json" "$HOST:$R/adni/stage90/c/score_c.json" \
    "$HOST:$R/adni/stage90/c/final_c.json" "$HOST:$R/adni/stage90/c/c.txt" "$OUT/" 2> /dev/null
echo "copied: $(ls "$OUT" | tr '\n' ' ')"
tail -3 "$OUT/logs/stage90_c.log"
