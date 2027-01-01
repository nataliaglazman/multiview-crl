#!/bin/bash
# Stage 364: the watcher against a made-up cluster (a folder and a pretend runai; nothing leaves this PC). After stage 353's test_auto353.sh.   bash test_auto364.sh WORK
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd) W=${1:?}; [ ! -e "$W" ] || { echo "$W exists"; exit 1; }; mkdir -p "$W"
B=out/burden_feasibility_20261102
fresh() {  # NAME 
    HERE=$W/$1/here FAKE=$W/$1/cluster; mkdir -p "$HERE" "$FAKE/state" "$FAKE/running" "$FAKE/$B/adni/logs" "$FAKE/$B/adni/stage353" "$FAKE/$B/adni/stage364"/{logs,curves}
    cp "$H"/{score,recount}364.py "$H"/job_{train,score}364.sh "$H"/banks.sha256 "$HERE/"; echo "MOCK 364 PASSES" > "$HERE/mock364.log"; touch -d '+1 second' "$HERE/mock364.log"
    cat > "$FAKE/remote.sh" <<EOT
#!/bin/bash
export FAKE=$FAKE
runai() {
    A=\$FAKE/$B/adni
    if [ "\$3" = list ]; then
        if [ -e \$FAKE/logout ]; then n=\$(cat \$FAKE/logout); [ \$n -gt 0 ] && { echo \$((n - 1)) > \$FAKE/logout; echo "token has expired, runai login"; return 0; }; fi
        echo " Workload  Type  Status"; cat \$FAKE/others 2> /dev/null; for j in \$(ls \$FAKE/state); do echo " \$j  Training  Runai  Running  nglazman Yes 1/1 1.00"; done; return 0
    fi
    name=\$4; all="\$*"; log=\$A/logs/\$(basename "\$(grep -o '[^ ]*\.log' <<< "\$all" | tail -n 1)"); tag=\$(basename \$log .log); tag=\${tag#stage364_}
    echo "\$name \$(ls \$FAKE/running | wc -l) \$(grep -c 'gpu-devices-request 1' <<< "\$all")" >> \$FAKE/submissions; touch \$FAKE/state/\$name
    case \$tag in con_* | ae_*) touch \$FAKE/running/\$name ;; esac
    ( echo START > \$log; sleep 3; word="JOB DONE \$tag"
      case \$tag in score) echo RESULT > \$A/stage364/result.txt; echo "012_S_3456" > \$A/stage364/result.json; echo "RECOUNT AGREES" > \$A/stage364/logs/recount.log; echo "\$(ls \$FAKE/running | wc -l)" > \$FAKE/running_at_score ;; esac
      [ "\$tag" = "\$(cat \$FAKE/behave 2> /dev/null)" ] && word="JOB FAILED: made up"
      rm -f \$FAKE/running/\$name; echo "2026 \$word" >> \$log ) > /dev/null 2>&1 &
    [ "\$tag" = "\$(cat \$FAKE/breaks 2> /dev/null)" ] && return 1
    return 0
}
export -f runai
exec bash -c "\${*//\/nfs\/home\/nglazman\/crl-2\/multiview-crl/\$FAKE}"
EOT
}
go() { GO=${GO-yes} S364_HERE=$HERE S364_REMOTE=$FAKE/remote.sh S364_POLL=1 timeout "${2:-300}" bash -c "$(cat "$H/auto364.sh")" > "$W/$1.log" 2>&1; echo "status $?"; }
names() { awk '{sub("burden-s364-", ""); print $1}' "$FAKE/submissions" 2> /dev/null | tr '\n' ' '; }
bad=0; want() { if [ "$2" = "$3" ]; then echo "ok: $1"; else echo "WRONG: $1: $2, wanted $3"; bad=1; fi; }
ALL=; for s in 1 2 3; do ALL="${ALL}con-32-s$s ae-32-s$s con-32x4-s$s ae-32x4-s$s "; done
fresh nogo; want "without a go" "$(GO= go nogo)" "status 1"; want "nothing submitted" "$(names)" ""
fresh whole; want "the whole path" "$(go whole)" "status 0"; want "twelve runs in order, then the score" "$(names)" "${ALL}score "
want "at most one other GPU run going at a submission" "$(head -n 12 "$FAKE/submissions" | awk '{print $2}' | sort -n | tail -n 1)" 1
want "no run going when the reads start" "$(cat "$FAKE/running_at_score")" 0
want "twelve jobs ask for one GPU" "$(awk '{s += $3} END {print s}' "$FAKE/submissions")" 12
want "a result with a subject ID stays there" "$(ls "$HERE/out/result.json" 2> /dev/null; grep -c 'not copied' "$W/whole.log")" 1
want "started again" "$(go again)" "status 0"; want "nothing is submitted twice" "$(names)" "${ALL}score "
for row in "burden-s350-a Pending 0/1" "burden-s352-a Failed 0/-" "burden-s353-final-s1 Pending 0/1"; do set -- $row
    fresh "wait_$1"; echo " $1  Training  Runai  $2  nglazman Yes $3 0.00" > "$FAKE/others"; want "$1 waits ($2 $3)" "$(go "wait_$1" 15)" "status 124"; want "no GPU run" "$(names)" ""
done
fresh over; echo " burden-s352-01  Training  Runai  Running  nglazman Yes 0/1 0.00" > "$FAKE/others"; echo "2026 JOB DONE x" > "$FAKE/$B/adni/logs/stage352_01.log"
want "a finished job still listed as Running 0/1 does not hold it up" "$(go over)" "status 0"; want "all jobs" "$(names)" "${ALL}score "
fresh fails; echo ae_32_s1 > "$FAKE/behave"; want "a failed run" "$(go fails)" "status 1"; want "no scoring" "$(names | grep -c score)" 0
n=$(names); want "no second try" "$(go fails2)" "status 1"; want "the same jobs" "$(names)" "$n"
fresh login; echo 3 > "$FAKE/logout"; echo con_32_s1 > "$FAKE/breaks"; want "a lost login, a call that breaks off" "$(go login)" "status 0"; want "each job once" "$(names)" "${ALL}score "
fresh changed; mkdir -p "$HERE/submitted" "$FAKE/$B/stage364"; date > "$HERE/submitted/con_32_s1"; echo other > "$FAKE/$B/stage364/score364.py"; want "other code there after a submission" "$(go changed)" "status 1"; want "nothing new" "$(names)" ""
echo "TEST AUTO 364 $([ $bad = 0 ] && echo PASSES || echo FAILS)"
