#!/bin/bash
# Stage 179's watcher (rules in causal/stage179/NOTES.md): polls every 10 minutes (up to 96 hours) until the three
# seeds' jobs log "stage 179 job done: 3 exports"; stops early on a traceback or when a started run's log has not
# changed for QUIET minutes (default 90). Then copies back only aggregates: each job's log, each run's log and
# report.json (per-block cross-view r and top-1 on validation), each checked for a subject ID first. The exports stay on
# the cluster; scoring (A179) is a separate CPU job on the cluster, submitted with the user's OK.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage179
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
QUIET=${QUIET:-90}
P=adni_n4_96_geo16pb_resdense_40k_a100
SEEDS="42 1 2"
mkdir -p "$S/logs" "$S/runs"
for poll in $(seq 1 576); do
    state=$(ssh -o BatchMode=yes "$HOST" "now=\$(date +%s); for s in $SEEDS; do f=$R/logs/${P}_s\$s.log; j=$R/logs/stage179_s\$s.log; \
        if [ ! -f \$f ]; then echo \"\$s waiting 0 0\"; continue; fi; age=\$(( (now - \$(stat -c %Y \$f)) / 60 )); \
        tb=\$(cat \$f \$j 2> /dev/null | grep -c Traceback); \
        if grep -q 'stage 179 job done: 3 exports' \$j 2> /dev/null; then echo \"\$s done \$age \$tb\"; \
        else echo \"\$s running \$age \$tb\"; fi; done") || { echo "$(date +%H:%M) the cluster did not answer"; sleep 600; continue; }
    done_n=$(awk '$2 == "done"' <<< "$state" | wc -l)
    errors=$(awk '{s += $4} END {print s + 0}' <<< "$state")
    stale=$(awk -v q="$QUIET" '$2 == "running" && $3 > q {print $1}' <<< "$state")
    step=$(ssh -o BatchMode=yes $HOST "grep -h '^step' $R/logs/${P}_s42.log 2> /dev/null | grep s/step | tail -1 \
        | grep -oE '^step +[0-9]+|[0-9.]+s/step\$' | tr '\n' ' '")
    echo "$(date +%H:%M) $done_n of 3 done; $errors tracebacks | s42: $step"
    [ "$done_n" = 3 ] && break
    [ "$errors" -gt 0 ] && { echo "a run raised a traceback"; break; }
    [ -n "$stale" ] && { echo "no change for $QUIET minutes in seeds: $stale"; break; }
    sleep 600
done
for s in $SEEDS; do
    for src in "logs/stage179_s$s.log" "logs/${P}_s$s.log" "runs/${P}_s$s/report.json"; do
        dst=$S/$(dirname "$src")/$(basename "$src")
        [ "$(dirname "$src")" = "runs/${P}_s$s" ] && dst=$S/runs/report_s$s.json
        scp -q -o BatchMode=yes "$HOST:$R/$src" "$dst.part" 2> /dev/null || continue
        if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$dst.part"; then echo "$src holds a subject ID: not kept"; rm -f "$dst.part"
        else mv "$dst.part" "$dst"; fi
    done
done
echo "$(date +%H:%M) copied back: $(ls $S/logs $S/runs | wc -l) files (aggregates only)"
