#!/bin/bash
# Stage 90 B: waits for burden-s90-b on the cluster (polls every 5 minutes), then copies back its aggregate reports
# (chart and score JSONs, b.txt, logs) into causal/stage90/b/. The exports' per-subject codes stay on the cluster.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
OUT=$D/causal/stage90/b
mkdir -p "$OUT/logs"
while true; do
    last=$(ssh -o BatchMode=yes "$HOST" "tail -1 $R/adni/logs/stage90_b.log 2> /dev/null")
    phase=$(ssh -o BatchMode=yes "$HOST" "runai training standard describe burden-s90-b --project nglazman 2> /dev/null | awk '/^Phase:/{print \$2}'")
    echo "$(date +%H:%M) phase ${phase:-?}: ${last:-no log yet}"
    case "$last" in *"stage 90 B DONE"*) break ;; esac
    case "$phase" in Failed | Succeeded | Completed | Error) break ;; esac
    sleep 300
done
scp -q -o BatchMode=yes "$HOST:$R/adni/logs/stage90_b.log" "$OUT/logs/"
scp -q -o BatchMode=yes "$HOST:$R/adni/stage90/logs/*" "$OUT/logs/" 2> /dev/null
scp -q -o BatchMode=yes "$HOST:$R/adni/stage90/chart_*.json" "$HOST:$R/adni/stage90/score_b.json" \
    "$HOST:$R/adni/stage90/b.txt" "$OUT/" 2> /dev/null
echo "copied: $(ls "$OUT" | tr '\n' ' ')"
tail -3 "$OUT/logs/stage90_b.log"
