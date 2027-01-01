#!/bin/bash
# Stage 493, part 2: the scoring inside burden-s355-recount2, a job of Natalia's that is up and idle; processors only. Starts it once, waits, brings back group results only.
#   bash inside493b.sh 42 [1 2]          DRY=1 in front: looks only; AGAIN=1: watches one that has begun
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
JOB=burden-s355-recount2 LOG=stage493_score_$(tr ' ' '_' <<< "$*").log B=back/net_$(tr ' ' '_' <<< "$*")
case "$*" in 42|"42 1 2") ;; *) say "copies: 42, or 42 1 2"; exit 1 ;; esac
exec 9> lock_score; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
for f in frozen frozen2 frozen3; do sha256sum -c --quiet $f.sha256 || { say "a frozen file changed"; exit 1; }; done
mkdir -p "$B"
if [ -z "${AGAIN:-}" ]; then
    need="stage476/frozen.sha256 stage481/frozen.sha256 stage486/frozen.sha256 stage487/frozen.sha256 stage418u/frozen_u.sha256 adni/stage493/check.json adni/stage493/local/set_D.npz adni/stage493/local/trips/D_4.npz adni/stage493/local/count_D.npz adni/stage486/local/trips/said_4.npz adni/stage486/local/count_said.npz"
    for s in "$@"; do need="$need adni/stage493/net/DONE_s$s"; [ $s = 42 ] || need="$need adni/stage487/s$s/local/trips/said_4.npz"; done
    missing=$(remote "cd $R; for f in $need; do [ -s \$f ] || echo \$f; done; ls -d adni/logs/$LOG 2> /dev/null | sed 's/^/ALREADY THERE: /'" < /dev/null) || { say "the cluster does not answer"; exit 1; }
    [ -z "$missing" ] || { say "missing, or there already: $missing"; exit 1; }
    [ -z "${DRY:-}" ] || { say "DRY: everything is there"; exit 0; }
    scp -q -o BatchMode=yes $(awk '{print $2}' frozen3.sha256) frozen3.sha256 "$HOST:$R/stage493/" < /dev/null && remote "cd $R/stage493 && sha256sum -c --quiet frozen3.sha256" < /dev/null || { say "copy failed"; exit 1; }
    out=$(remote "timeout 60 runai training standard exec $JOB --project nglazman -- bash $REPO/$D/stage493/start493b.sh $*" < /dev/null 2>&1); say "$(tail -n 1 <<< "$out" | cut -c1-200)"
    grep -q '^started in' <<< "$out" || exit 1
fi
shown=0
for ((n = 0; n < 900; n++)); do
    log=$(remote "cat $R/adni/logs/$LOG 2> /dev/null" < /dev/null | tr -d '\000' | grep -vE '[0-9]{3}_S_[0-9]{3,5}' | cut -c1-300)
    now=$(grep -c . <<< "$log"); [ "$now" -gt "$shown" ] && [ -n "$log" ] && { tail -n +$((shown + 1)) <<< "$log"; shown=$now; }
    case "$(tail -n 1 <<< "$log")" in *"JOB DONE"*) end=0; break ;; *"JOB FAILED"*) end=1; break ;; esac
    sleep 8
done
N=stage493/net/score
for f in $N/answer.txt $N/answer.json $N/recount.txt $(for s in "$@"; do echo $N/s$s/made.json; done) logs/$LOG; do
    k=$(remote "test -s $R/adni/$f && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f" < /dev/null)
    t=$(sed "s#^$N/##; s#/#_#g" <<< "$f")
    [ "$k" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "$B/$t" < /dev/null || say "not copied: $f (${k:-missing})"
done
say "WATCHER DONE, ${end:-no} end"
[ "${end:-1}" = 0 ]
