#!/bin/bash
# Stage 326's watcher, started from memory after the submission. Every 10 minutes: the cluster's done and failed marks, how far its runs
# are, how often a moved run went on or began again, and this PC's whole-brain runs. Nothing here acts on the cluster's job list, which
# misreports. When the part's region runs are done it copies their logs, reports, final networks and codes back (checksums compared).
#   first   g01 and g09, 20 runs: then first326.py reads them, and the watcher ends (it does not wait for this PC's runs)
#   all     all runs (160, or 90 if the first part ruled out one kind of batches), once the other 14 regions were submitted: when this PC's 30 runs
#           are done too, score326.sh reads the stage
#   setsid nohup bash -c "$(cat causal/stage326/wait326.sh)" wait326.sh s326a40 first > causal/stage326/logs/wait_s326a40_first.log 2>&1 &
#   bash causal/stage326/wait326.sh s326a40 first copy      only copies back (or finishes a copy that stopped)
set -uo pipefail
cd "${ROOT:-/home/ng24/projects/multiview-crl}" || exit 1   # a test sets ROOT, R and HERE
TAG=${1:?usage: wait326.sh TAG first|all [copy]} PART=${2:?first or all}
case $PART in first) REG="01 09" ;; all) REG=$(seq -w 0 15 | tr '\n' ' ') ;; *) echo "first or all, not $PART"; exit 1 ;; esac
REST="alike random"
[ $PART = first ] || [ ! -e out/burden_feasibility_20261102/causal/stage326/run/first_$TAG.txt ] || REST=$(sed -n 's/^  KINDS THAT FOLLOW: //p' out/burden_feasibility_20261102/causal/stage326/run/first_$TAG.txt)
ANY="g($(sed 's/ *$//; s/ /|/g' <<< "$REG"))"
D=out/burden_feasibility_20261102
S=$D/causal/stage326
HOST=aicheadnode
R=${R:-/nfs/home/nglazman/crl-2/multiview-crl/$D}
HERE=${HERE:-/data/natalia/synthetic_banks/stage326/cluster}
P=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos
KINDS="s10000 s20000 s30000 s40000 s50000 floor"
remote() { timeout 600 ssh -o BatchMode=yes -o ConnectTimeout=30 "$HOST" "$@"; }
say() { echo "$(date '+%F %T') $*"; }
names() {
    local kind k s r kinds
    for kind in alike random; do for k in $REG; do
        case $k in 01 | 09) kinds="alike random" ;; *) kinds=$REST ;; esac
        case " $kinds " in *" $kind "*) ;; *) continue ;; esac
        r=; [ $kind = random ] && r=_nb1999
        for s in 6 7 8 9 10; do echo "${P}_${TAG}_g$k${r}_codebatch_predict0_c8_50k_s$s"; done
    done; done
}
N=$(names | wc -l)
copy_back() {
    local list=$S/run/files_${TAG}_$PART.txt n mine theirs files=$((N * 9))
    mkdir -p $HERE $S/bundles $S/run
    for n in $(names); do
        printf '%s\n' "logs/$n.log" "runs/$n/report.json" "runs/$n/model.pt"
        for f in $KINDS; do echo "stage326/bundles/$n.$f.npz"; done
    done > $list
    [ "$(wc -l < $list)" = $files ] || { say "FAILED: the list of files is not $files long"; return 1; }
    rsync -a -z --files-from=$list -e "ssh -o BatchMode=yes" "$HOST:$R/" $HERE/ || { say "FAILED: rsync"; return 1; }
    mine=$(cd $HERE && xargs sha256sum < "$OLDPWD/$list") theirs=$(remote "cd $R && xargs sha256sum" < $list)
    [ "$(wc -l <<< "$mine")" = $files ] && [ "$mine" = "$theirs" ] || { say "FAILED: a copied file is not the cluster's"; return 1; }
    for n in $(names); do
        [ -e "$D/runs/$n" ] || ln -s "$HERE/runs/$n" "$D/runs/$n"
        [ -e "$D/logs/$n.log" ] || cp "$HERE/logs/$n.log" "$D/logs/$n.log"
        for f in $KINDS; do [ -e "$S/bundles/$n.$f.npz" ] || cp "$HERE/stage326/bundles/$n.$f.npz" "$S/bundles/$n.$f.npz"; done
    done
    remote "ls $R/stage326/aside 2> /dev/null" > $S/run/restarts_$TAG.txt
    say "the $N region runs are copied back, $files files, checksums equal; $(grep -c . $S/run/restarts_$TAG.txt) times a run began again from step 0"
}
if [ "${3:-}" = copy ]; then copy_back; exit; fi
end=$(( $(date +%s) + 120 * 3600 )) copied=0 last=""
while [ "$(date +%s)" -lt $end ]; do
    marks=$(remote "ls $R/stage326 2> /dev/null; echo end" 2> /dev/null) || marks="(no answer)"
    total=$(grep -cE "^DONE_${TAG}_${ANY}_" <<< "$marks")
    failed=$(grep -E "^FAILED_${TAG}_${ANY}_" <<< "$marks" | tr '\n' ' ')
    seeds=$(for s in 6 7 8 9 10; do printf 's%s %s ' $s "$(grep -cE "^DONE_${TAG}_${ANY}_.*_s$s$" <<< "$marks")"; done)
    begun=$(remote "cd $R/logs && ls | grep -c '_${TAG}_g'; cat *_${TAG}_g*_50k_s*.log 2> /dev/null | tr -d '\0' | grep -ac '^resumed at step'; ls ../stage326/aside 2> /dev/null | wc -l" 2> /dev/null | tr '\n' ' ') || begun="? ? ?"
    here=$(grep -c ' done ' $S/logs/long_whole_${TAG#s326}.log 2> /dev/null)
    now="cluster: $total of $N done (of $((N / 5)) a seed: $seeds); runs begun, times a run went on after a move, times from step 0 again: $begun; failed: ${failed:-none}; this PC: ${here:-0} of 30 done"
    [ "$now" = "$last" ] || say "$now"
    last=$now
    if [ $copied = 0 ] && [ "$total" = $N ]; then copy_back || exit 1; copied=1; fi
    if [ $copied = 1 ] && [ $PART = first ]; then
        PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
            "$HOME/miniconda3/envs/monai_env/bin/python" $S/first326.py $TAG > $S/logs/first_$TAG.log 2>&1 || { say "FAILED: first326.py (logs/first_$TAG.log)"; exit 1; }
        say "FIRST PART READ: $(grep 'THE FIRST PART' $S/run/first_$TAG.txt)"
        exit 0
    fi
    if [ -n "$failed" ] && [ $((total + $(wc -w <<< "$failed"))) = $N ]; then say "STOPPED: failed runs: $failed; nothing is read"; exit 1; fi
    if [ $copied = 1 ] && grep -q "STAGE 326 whole TRAINED" $S/logs/long_whole_${TAG#s326}.log; then
        say "all $((N + 30)) runs are done; reading"
        bash $S/score326.sh $TAG > $S/logs/score.log 2>&1 || { say "FAILED: score326.sh (logs/score.log)"; exit 1; }
        say "STAGE 326 READ: run/read.txt"
        exit 0
    fi
    if [ $PART = all ] && ! kill -0 "$(cat $S/long_whole.pid)" 2> /dev/null && ! grep -q "STAGE 326 whole TRAINED" $S/logs/long_whole_${TAG#s326}.log; then say "FAILED: this PC's runs stopped before the end"; exit 1; fi
    sleep 600
done
say "gave up after 120 hours"
exit 1
