#!/bin/bash
# Stage 487: sends its two jobs once, waits for their ends, brings back group results only.   bash go487.sh      DRY=1 in front: looks only
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
mkdir -p back; exec 9> lock_train; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
sha256sum -c --quiet frozen.sha256 || { say "a frozen file changed"; exit 1; }
if ! grep -qxF burden-s487-net-s2 submitted.txt 2> /dev/null; then
    list=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$list" || { say "Run:ai does not answer: stop"; exit 1; }
    grep -q "burden-s487" <<< "$list" && ! grep -q burden-s487-net-s1 submitted.txt 2> /dev/null && { say "a job of stage 487 exists already: stop"; exit 1; }
    waiting=$(grep Pending <<< "$list" | grep -oE 'burden-s[0-9]+[a-z0-9-]*' | tr '\n' ' '); [ -z "$waiting" ] || say "also waiting for room: $waiting"
    need="stage476/frozen.sha256 stage481/frozen.sha256 stage486/frozen.sha256 stage418u/frozen_u.sha256 stage301/run_resumable.sh stage305/region305.py adni/stage481/asked_B.npz adni/stage481/local/set_asked.npz adni/stage481/net.json adni/stage486/answer.json adni/stage486/scanner.json adni/stage212/parcels212.npz adni/bank_n4_96/train_t1.npy"
    for s in 1 2; do need="$need adni/runs/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s$s/report.json"; for x in 333/exports/X_ 418p/exports/X_aimlocal418_small256w0_; do need="$need adni/stage${x/X/adni_n4_96_codebatch_predict0}c512_20k_j1p5_aeenc_scanonly_s${s}_step20000.npz"; done; done
    missing=$(remote "cd $R; for f in $need; do [ -s \$f ] || echo \$f; done; ls -d adni/runs/*aimalign481*_s1 adni/runs/*aimalign481*_s2 adni/stage487 adni/logs/stage487* 2> /dev/null | sed 's/^/ALREADY THERE: /'" < /dev/null) || { say "the cluster does not answer: stop"; exit 1; }
    [ -z "$missing" ] || { say "missing, or there already: $missing"; exit 1; }
    [ -z "${DRY:-}" ] || { say "DRY: everything is there; would send burden-s487-net-s1 and burden-s487-net-s2 with $GPU"; exit 0; }
    remote "mkdir $R/stage487 $R/adni/stage487" < /dev/null && scp -q -o BatchMode=yes $(awk '{print $2}' frozen.sha256) frozen.sha256 "$HOST:$R/stage487/" < /dev/null && remote "cd $R/stage487 && sha256sum -c --quiet frozen.sha256" < /dev/null || { say "the files were not copied whole"; exit 1; }
    say "files copied and checked"
    for s in 1 2; do
        out=$(remote "runai training standard submit burden-s487-net-s$s --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $GPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage487/job487.sh $s >> $D/adni/logs/stage487_s$s.log 2>&1\"" 2>&1 < /dev/null) || { say "Run:ai refused burden-s487-net-s$s: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
        echo "burden-s487-net-s$s" >> submitted.txt; say "sent burden-s487-net-s$s"
    done
fi
shown=(0 0 0) end=(- "" "")
for ((n = 0; n < 1440; n++)); do
    for s in 1 2; do
        [ -z "${end[$s]}" ] || continue
        log=$(remote "cat $R/adni/logs/stage487_s$s.log 2> /dev/null" < /dev/null | tr -d '\000' | grep -vE '[0-9]{3}_S_[0-9]{3,5}' | cut -c1-300)
        now=$(grep -c . <<< "$log"); [ "$now" -gt "${shown[$s]}" ] && [ -n "$log" ] && { tail -n +$((shown[$s] + 1)) <<< "$log" | grep -E "^[0-9-]+ [0-9:]+ |FAILED" | sed "s/^/seed $s: /"; shown[$s]=$now; }
        case "$(tail -n 1 <<< "$log")" in *"JOB DONE"*) end[$s]=done ;; *"JOB FAILED"*) end[$s]=failed ;; esac
    done
    [ -n "${end[1]}" ] && [ -n "${end[2]}" ] && break
    sleep 60
done
for f in curves/B1.json curves/B2.json s1/made.json s2/made.json answer.txt answer.json recount.txt; do
    k=$(remote "test -s $R/adni/stage487/$f && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/stage487/$f" < /dev/null)
    [ "$k" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/stage487/$f" "back/${f//\//_}" < /dev/null || say "not copied: $f (${k:-missing})"
done
for s in 1 2; do scp -q -o BatchMode=yes "$HOST:$R/adni/logs/stage487_s$s.log" back/ < /dev/null; done
say "WATCHER DONE, seed 1 ${end[1]:-no end}, seed 2 ${end[2]:-no end}"
[ "${end[1]}${end[2]}" = donedone ]
