#!/bin/bash
# Stage 300's watcher (rules in causal/stage300/NOTES.md, written 21 Dec 18:49 before any code or result), started by
# submit300.sh from memory. Every 10 minutes: done marks per seed, runs started, restarts, tracebacks, the job list's
# states (reported only: the list misreports, so nothing here acts on it). When seed 166's 14 runs are done: copies them
# back (runs, logs, bundles; checksums compared) and runs score300.sh early. When all 70 are done: copies the rest and
# runs score300.sh full. Gives up after 60 hours.
set -uo pipefail
cd /home/ng24/projects/multiview-crl
D=out/burden_feasibility_20261102
S=$D/causal/stage300
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
P=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos
SEEDS="166 167 168 169 170"
NEW="g00 g01 g02 g03 g04 g05 g06 g07 g08 g11 g12 g13 g14 g15"
remote() { timeout 300 ssh -o BatchMode=yes -o ConnectTimeout=30 "$HOST" "$@"; }
copy_seed() { # SEED: copy its 14 runs, logs and bundles back (a copy already here is kept if it matches) and compare checksums
    local s=$1 p n here there
    mkdir -p $S/bundles $S/logs/runai
    for p in $NEW; do
        n=${P}_${p}_codebatch_predict0_c8_20k_s$s
        if [ ! -e $D/runs/$n ]; then scp -q -r -o BatchMode=yes "$HOST:$R/runs/$n" "$D/runs/$n" || { echo "FAILED: copying runs/$n"; return 1; }; fi
        if [ ! -e $D/logs/$n.log ]; then scp -q -o BatchMode=yes "$HOST:$R/logs/$n.log" "$D/logs/$n.log" || { echo "FAILED: copying $n.log"; return 1; }; fi
        for b in $n.npz $n.floor.npz; do
            if [ ! -e $S/bundles/$b ]; then scp -q -o BatchMode=yes "$HOST:$R/stage300/bundles/$b" "$S/bundles/$b" || { echo "FAILED: copying $b"; return 1; }; fi
        done
        scp -q -o BatchMode=yes "$HOST:$R/stage300/logs/job_${p}_s$s.log" "$S/logs/runai/" || echo "(no job log for $p s$s)"
        here=$(cd $D && sha256sum runs/$n/* logs/$n.log && cd causal/stage300 && sha256sum bundles/$n.npz bundles/$n.floor.npz)
        there=$(remote "cd $R && sha256sum runs/$n/* logs/$n.log && cd stage300 && sha256sum bundles/$n.npz bundles/$n.floor.npz")
        [ "$here" = "$there" ] || { echo "FAILED: $n's copy differs from the cluster's"; return 1; }
    done
    echo "$(date '+%F %T') copied seed $s's 14 runs, logs and bundles back (checksums match the cluster's)"
}
end=$(( $(date +%s) + 60 * 3600 ))
early=0
while [ "$(date +%s)" -lt $end ]; do
    marks=$(remote "ls $R/stage300/ 2> /dev/null | grep '^DONE_'" 2> /dev/null) || marks=""
    started=$(remote "ls $R/logs 2> /dev/null | grep -c '^${P}_g[01][0-9]_codebatch_predict0_c8_20k_s1[67][0-9]\.log$'" 2> /dev/null) || started="?"
    restarts=$(remote "ls $R/stage300/preempted 2> /dev/null | wc -l" 2> /dev/null) || restarts="?"
    crashed=$(remote "cd $R/logs && grep -l Traceback ${P}_g[01][0-9]_codebatch_predict0_c8_20k_s1[67][0-9].log 2> /dev/null | sed 's/${P}_//; s/_codebatch_predict0_c8_20k//' | tr '\n' ' '" 2> /dev/null) || crashed=""
    per=""
    total=0
    for s in $SEEDS; do
        k=$(grep -c "_s$s$" <<< "$marks")
        per="$per s$s $k/14"
        total=$((total + k))
    done
    states=$(remote "runai training standard list --project nglazman 2> /dev/null | grep -oE 'burden-s300-g[0-9]+-s[0-9]+ +[A-Za-z]+ +[A-Za-z]+ +[A-Za-z]+' | awk '{print \$4}' | sort | uniq -c | tr -s ' ' | tr '\n' ' '" 2> /dev/null) || states=""
    echo "$(date '+%F %T') done $total of 70 ($per ); logs started $started; restarts $restarts; tracebacks: ${crashed:-none}; list (not trusted): ${states:-none}"
    if [ $early = 0 ] && [ "$(grep -c '_s166$' <<< "$marks")" = 14 ]; then
        if copy_seed 166 && bash $S/score300.sh early > $S/logs/score_early.log 2>&1; then
            echo "$(date '+%F %T') EARLY READ (seed 166) written: $S/run/rules_early.txt"
        else
            echo "$(date '+%F %T') the early read failed (log $S/logs/score_early.log); the full read still follows"
        fi
        early=1
    fi
    if [ $total = 70 ]; then
        for s in $SEEDS; do copy_seed $s || exit 1; done
        bash $S/score300.sh full > $S/logs/score.log 2>&1 || { echo "$(date '+%F %T') FAILED: score300.sh full (log $S/logs/score.log)"; exit 1; }
        echo "$(date '+%F %T') STAGE 300 SCORED: $S/run/rules.txt"
        echo "$(date '+%F %T') STAGE 300 DONE"
        exit 0
    fi
    sleep 600
done
echo "$(date '+%F %T') gave up after 60 hours"
exit 1
