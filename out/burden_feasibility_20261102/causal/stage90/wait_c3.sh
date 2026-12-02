#!/bin/bash
# Stage 90 C3: waits for burden-s90-c3 on the cluster (polls every 10 minutes), then copies back its aggregate reports
# (c3.txt, final_c3.json, chart and score JSONs, the analysis logs and the three training logs) into causal/stage90/c3/.
# The runs, exports and chart codes stay on the cluster.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
OUT=$D/causal/stage90/c3
P=adni_codebatch_predict1_c32_20k
mkdir -p "$OUT/logs"
while true; do
    last=$(ssh -o BatchMode=yes "$HOST" "tail -1 $R/adni/logs/stage90_c3.log 2> /dev/null")
    phase=$(ssh -o BatchMode=yes "$HOST" "runai training standard describe burden-s90-c3 --project nglazman 2> /dev/null | awk '/^Phase:/{print \$2}'")
    echo "$(date +%H:%M) phase ${phase:-?}: ${last:-no log yet}"
    case "$last" in *"stage 90 C3 DONE"*) break ;; esac
    case "$phase" in Failed | Succeeded | Completed | Error) break ;; esac
    sleep 600
done
scp -q -o BatchMode=yes "$HOST:$R/adni/logs/stage90_c3.log" "$HOST:$R/adni/logs/${P}_s*.log" "$OUT/logs/"
scp -q -o BatchMode=yes "$HOST:$R/adni/stage90/c3/logs/*" "$OUT/logs/" 2> /dev/null
scp -q -o BatchMode=yes "$HOST:$R/adni/stage90/c3/chart_*.json" "$HOST:$R/adni/stage90/c3/score_c3.json" \
    "$HOST:$R/adni/stage90/c3/final_c3.json" "$HOST:$R/adni/stage90/c3/c3.txt" "$OUT/" 2> /dev/null
echo "copied: $(ls "$OUT" | tr '\n' ' ')"
tail -3 "$OUT/logs/stage90_c3.log"
