#!/bin/bash
# Stage 316's watcher (rules: causal/stage316/NOTES.md), started by submit316.sh from memory. Every 10 minutes: done and failed
# marks, each run's last step, restarts. When all 12 runs are done it copies their codes, logs and reports back (checksums compared;
# the networks stay on the cluster) and runs score316.py once. It stops if a run has failed and the others are done, or after 96 hours.
set -uo pipefail
cd /home/ng24/projects/multiview-crl
D=out/burden_feasibility_20261102
S=$D/causal/stage316
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
P=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos
PY=$HOME/miniconda3/envs/monai_env/bin/python
remote() { timeout 300 ssh -o BatchMode=yes -o ConnectTimeout=30 "$HOST" "$@"; }
say() { echo "$(date '+%F %T') $*"; }
get() { # REMOTE LOCAL: copy and compare
    scp -q -o BatchMode=yes "$HOST:$1" "$2" && [ "$(remote "sha256sum $1" | cut -c1-64)" = "$(sha256sum "$2" | cut -c1-64)" ]
}
end=$(( $(date +%s) + 96 * 3600 ))
while [ "$(date +%s)" -lt $end ]; do
    state=$(remote "cd $R && ls stage316 | grep -E '^(DONE|FAILED)_' | tr '\n' ' '; echo; for p in g01 g05 g10 g11; do for s in 166 167 168; do f=logs/${P}_\${p}_codebatch_predict0_c8_80k_s\$s.log; echo -n \"\$p/\$s:\"; if [ -e \$f ]; then tail -c 2000 \$f | tr -d '\0' | grep -aoE '^step +[0-9]+' | tail -n 1 | grep -oE '[0-9]+' | tr '\n' ' '; else echo -n '- '; fi; done; done; echo; ls stage316/aside 2> /dev/null | wc -l; cat logs/${P}_g[01][015]_codebatch_predict0_c8_80k_s16[678].log 2> /dev/null | grep -ac '^resumed at step'; true") || state=""
    marks=$(sed -n 1p <<< "$state")
    done=$(grep -o "DONE_" <<< "$marks" | wc -l) failed=$(grep -o "FAILED_[^ ]*" <<< "$marks" | tr '\n' ' ')
    if [ -z "$state" ]; then say "the cluster did not answer"; else
        say "done $done of 12; failed: ${failed:-none}; last steps $(sed -n 2p <<< "$state"); moved aside $(sed -n 3p <<< "$state"), carried on $(sed -n 4p <<< "$state")"
    fi
    if [ -n "$failed" ] && [ $((done + $(wc -w <<< "$failed"))) = 12 ]; then say "STOPPED: failed runs: $failed; nothing is scored"; exit 1; fi
    if [ "$done" = 12 ]; then
        mkdir -p $S/codes $S/logs/runai $S/reports
        for p in g01 g05 g10 g11; do
            for s in 166 167 168; do
                n=${P}_${p}_codebatch_predict0_c8_80k_s$s
                get $R/stage316/codes/${p}_s$s.npz $S/codes/${p}_s$s.npz || { say "FAILED: copying $p s$s's codes"; exit 1; }
                get $R/logs/$n.log $D/logs/$n.log || { say "FAILED: copying $n.log"; exit 1; }
                get $R/runs/$n/report.json $S/reports/$n.json || { say "FAILED: copying $n's report"; exit 1; }
                get $R/stage316/logs/job_${p}_s$s.log $S/logs/runai/job_${p}_s$s.log || say "(no job log for $p s$s)"
            done
        done
        say "copied 12 runs' codes, logs and reports (checksums match)"
        PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONWARNINGS=ignore $PY $S/score316.py --codes $S/codes --logs $D/logs --out $S/run --workers 8 \
            > $S/logs/score.log 2>&1 || { say "FAILED: score316.py (log $S/logs/score.log)"; exit 1; }
        say "STAGE 316 SCORED: $S/run/score.txt"
        exit 0
    fi
    sleep 600
done
say "gave up after 96 hours"
exit 1
