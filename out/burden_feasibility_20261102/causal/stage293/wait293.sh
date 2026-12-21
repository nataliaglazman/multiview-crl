#!/bin/bash
# Stage 293's watcher, started by submit293.sh from memory. Every 10 minutes: the ten Run:ai runs' DONE marks on the
# cluster, the jobs' states from the list command, restarts (runs moved to stage293/preempted/) and tracebacks. When all
# ten are done: each run and its log are copied back to the PC's runs/ and logs/ (names checked absent first; every
# file's checksum compared with the cluster's), then scored on the PC with run293.sh score (bundles, read293.py,
# rules293.py -> causal/stage293/run/rules.txt). Gives up after 48 hours.
set -uo pipefail
cd /home/ng24/projects/multiview-crl
D=out/burden_feasibility_20261102
S=$D/causal/stage293
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
P=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos
SEEDS="166 167 168 169 170"
name() { if [ "$1" = eg10 ]; then echo "${P}_g10_codebatch_predict0_c8_20k_s$2"; else echo "${P}_g09_nb1999_codebatch_predict0_c8_20k_s$2"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
names=""
for arm in eg10 eg09; do for s in $SEEDS; do names="$names $(name $arm $s)"; done; done
end=$(( $(date +%s) + 48 * 3600 ))
while true; do
    marks=$(remote "ls $R/stage293/" 2> /dev/null | grep -c '^DONE_eg')
    restarts=$(remote "ls $R/stage293/preempted 2> /dev/null | wc -l" 2> /dev/null)
    steps=$(remote "cd $R/logs && for n in $names; do s=\$(tail -c 2000 \$n.log 2> /dev/null | tr -d '\000' | grep -oE '^step +[0-9]+' | tail -n 1 | awk '{print \$2}'); echo \${s:--}; done" 2> /dev/null | tr '\n' ' ')
    bad=$(remote "cd $R && grep -l Traceback $(for n in $names; do printf 'logs/%s.log ' $n; done) stage293/preempted/*/*.log 2> /dev/null" 2> /dev/null | tr '\n' ' ')
    jobs=$(remote "runai training standard list --project nglazman 2>&1" 2> /dev/null | awk '/burden-s293-/ {print $1 "=" $4}' | tr '\n' ' ')
    echo "$(date '+%F %T') done $marks of 10; last steps (eg10 then eg09, seeds 166-170): $steps; restarts ${restarts:-?}; jobs: ${jobs:-none listed}${bad:+; TRACEBACKS: $bad}"
    [ "$marks" = 10 ] && break
    [ "$(date +%s)" -lt $end ] || { echo "$(date '+%F %T') gave up after 48 hours"; exit 1; }
    sleep 600
done
for n in $names; do
    if [ -e $D/runs/$n ] || [ -e $D/logs/$n.log ]; then echo "$n already exists on the PC: not copied"; exit 1; fi
    remote "grep -qx DONE $R/logs/$n.log" || { echo "$n: the cluster's log has no DONE line"; exit 1; }
    scp -q -r -o BatchMode=yes "$HOST:$R/runs/$n" "$D/runs/$n" && scp -q -o BatchMode=yes "$HOST:$R/logs/$n.log" "$D/logs/$n.log" \
        || { echo "$(date '+%F %T') copy failed: $n"; exit 1; }
    here=$(cd $D && sha256sum runs/$n/* logs/$n.log)
    there=$(remote "cd $R && sha256sum runs/$n/* logs/$n.log")
    [ "$here" = "$there" ] || { echo "$n: the copy's checksums differ from the cluster's"; exit 1; }
done
echo "$(date '+%F %T') copied ten runs and their logs back (checksums match the cluster's)"
bash $S/run293.sh score || { echo "$(date '+%F %T') scoring failed"; exit 1; }
echo "$(date '+%F %T') STAGE 293 DONE"
