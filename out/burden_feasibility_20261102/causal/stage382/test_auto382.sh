#!/bin/bash
# Stage 382: the watcher against a made-up cluster (a folder and a pretend runai; nothing leaves this PC). After stage 364's.   bash test_auto382.sh WORK
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd) W=${1:?}; [ ! -e "$W" ] || { echo "$W exists"; exit 1; }; mkdir -p "$W"
B=out/burden_feasibility_20261102
fresh() {
    HERE=$W/$1/here FAKE=$W/$1/cluster; mkdir -p "$HERE" "$FAKE/state" "$FAKE/running" "$FAKE/$B/adni/logs" "$FAKE/$B/adni/stage382"/{logs,curves,match}
    cp -p "$H"/{warm,whole382,cubes382,match382,score382,bias382,recount382}.py "$H"/job_{train,score}382.sh "$H"/{check_copy382.log,rules_frozen.md} "$HERE/"; echo "MOCK 382 PASSES" > "$HERE/mock382.log"; touch -d '+1 second' "$HERE/mock382.log"
    cat > "$FAKE/remote.sh" <<EOT
#!/bin/bash
export FAKE=$FAKE
runai() {
    A=\$FAKE/$B/adni
    if [ "\$3" = list ]; then
        if [ -e \$FAKE/logout ]; then n=\$(cat \$FAKE/logout); [ \$n -gt 0 ] && { echo \$((n - 1)) > \$FAKE/logout; echo "token has expired, runai login"; return 0; }; fi
        echo " Workload  Type  Status"; for j in \$(ls \$FAKE/state); do echo " \$j  Training  Runai  Running  nglazman Yes 1/1 1.00"; done; return 0
    fi
    name=\$4; all="\$*"; log=\$A/logs/\$(basename "\$(grep -o '[^ ]*\.log' <<< "\$all" | tail -n 1)"); tag=\$(basename \$log .log); tag=\${tag#stage382_}
    echo "\$name \$(ls \$FAKE/running | wc -l) \$(grep -c 'gpu-devices-request 1' <<< "\$all")" >> \$FAKE/submissions; touch \$FAKE/state/\$name
    case \$tag in swap_*) touch \$FAKE/running/\$name ;; esac
    ( echo START > \$log; sleep 4; word="JOB DONE \$tag"
      case \$tag in late) for f in amount bias; do echo RESULT > \$A/stage382/\$f.txt; echo "012_S_3456" > \$A/stage382/\$f.json; done; echo "RECOUNT AGREES" > \$A/stage382/logs/recount.log; echo "\$(ls \$FAKE/running | wc -l)" > \$FAKE/running_at_score ;; esac
      [ "\$tag" = "\$(cat \$FAKE/behave 2> /dev/null)" ] && word="JOB FAILED: made up"
      rm -f \$FAKE/running/\${name:?}; echo "2026 \$word" >> \$log ) > /dev/null 2>&1 &
    [ "\$tag" = "\$(cat \$FAKE/breaks 2> /dev/null)" ] && return 1
    return 0
}
export -f runai
exec bash -c "\${*//\/nfs\/home\/nglazman\/crl-2\/multiview-crl/\$FAKE}"
EOT
}
go() { GO=${GO-yes} S382_HERE=$HERE S382_REMOTE=$FAKE/remote.sh S382_POLL=1 timeout "${2:-120}" bash -c "$(cat "$H/auto382.sh")" > "$W/$1.log" 2>&1; echo "status $?"; }
names() { awk '{sub("burden-s382-", ""); print $1}' "$FAKE/submissions" 2> /dev/null | tr '\n' ' '; }
bad=0; want() { if [ "$2" = "$3" ]; then echo "ok: $1"; else echo "WRONG: $1: $2, wanted $3"; bad=1; fi; }
ALL="swap-32-s1 swap-32-s2 early swap-32-s3 late "
fresh nogo; want "without a go" "$(GO= go nogo)" "status 1"; want "nothing submitted" "$(names)" ""
fresh whole; want "the whole path" "$(go whole)" "status 0"; want "two runs and the early job, then the third, then the late job" "$(names)" "$ALL"
want "at most one other GPU run going when a run is submitted" "$(grep swap "$FAKE/submissions" | awk '{print $2}' | sort -n | tail -n 1)" 1
want "no run going when the reads start" "$(cat "$FAKE/running_at_score")" 0
want "three jobs ask for one GPU" "$(awk '{s += $3} END {print s}' "$FAKE/submissions")" 3
want "a result with a subject ID stays there" "$(ls "$HERE"/out/*.json 2> /dev/null; grep -c 'not copied' "$W/whole.log")" 2
want "started again" "$(go again)" "status 0"; want "nothing is submitted twice" "$(names)" "$ALL"
fresh fails; echo swap_32_s1 > "$FAKE/behave"; want "a failed run" "$(go fails)" "status 1"; want "no late job" "$(names | grep -c late)" 0
n=$(names); want "no second try" "$(go fails2)" "status 1"; want "the same jobs" "$(names)" "$n"
fresh login; echo 3 > "$FAKE/logout"; echo swap_32_s1 > "$FAKE/breaks"; want "a lost login, a call that breaks off" "$(go login)" "status 0"; want "each job once" "$(names)" "$ALL"
fresh changed; mkdir -p "$HERE/submitted" "$FAKE/$B/stage382"; date > "$HERE/submitted/swap_32_s1"; echo other > "$FAKE/$B/stage382/score382.py"; want "other code there after a submission" "$(go changed)" "status 1"; want "nothing new" "$(names)" ""
fresh edited; echo "# x" >> "$HERE/cubes382.py"; touch -d '+2 seconds' "$HERE/mock382.log"; want "a file changed after the pins" "$(go edited)" "status 1"; want "nothing sent" "$(names)" ""
echo "TEST AUTO 382 $([ $bad = 0 ] && echo PASSES || echo FAILS)"
