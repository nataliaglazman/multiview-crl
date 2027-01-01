#!/bin/bash
# Stage 353: the watcher against a made-up cluster (a folder and a pretend runai; nothing leaves this PC).   bash test_auto353.sh WORK
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd) W=$1; mkdir -p "$W"
fresh() {  # NAME: a clean copy of this folder and an empty cluster
    HERE=$W/$1/here FAKE=$W/$1/cluster; mkdir -p "$HERE" "$FAKE/state"; cp "$H"/*.py "$H"/*.sh "$H"/check_copy353.log "$HERE/"
    for x in mock353 trial353; do sed -n 's/.*\^\(MOCK 353 PASSES\|TRIAL DONE\).*/\1/p' "$HERE/auto353.sh" > "$HERE/$x.log"; done; touch "$HERE"/*.log
    cat > "$FAKE/remote.sh" <<EOT
#!/bin/bash
export FAKE=$FAKE BEHAVE=$FAKE/behave
[ -e \$FAKE/down ] && { n=\$(cat \$FAKE/down); if [ \$n -gt 0 ]; then echo \$((n - 1)) > \$FAKE/down; exit 255; fi; }
runai() {
    if [ "\$3" = list ]; then
        if [ -e \$FAKE/logout ]; then n=\$(cat \$FAKE/logout); [ \$n -gt 0 ] && { echo \$((n - 1)) > \$FAKE/logout; echo "token has expired, runai login"; return 0; }; fi
        echo " Workload  Type  Status"; cat \$FAKE/others 2> /dev/null; for j in \$(ls \$FAKE/state); do echo " \$j  Training  Runai  Running  nglazman Yes 1/1 1.00"; done; return 0
    fi
    name=\$4; echo "\$(date +%s.%N) \$name \$(ls \$FAKE/running 2> /dev/null | wc -l)" >> \$FAKE/submissions; touch \$FAKE/state/\$name; mkdir -p \$FAKE/running
    all="\$*"; log=\$(grep -o '[^ ]*\.log' <<< "\$all" | tail -n 1); log=\$FAKE/\${log#out/}; log=\${log/burden_feasibility_20261102/out/burden_feasibility_20261102}; log=\$FAKE/out/burden_feasibility_20261102/adni/logs/\$(basename \$log)
    case \$name in *tune-* | *final-*) touch \$FAKE/running/\$name ;; esac
    ( echo START > \$log; sleep 4; word="JOB DONE x"; [ "\$name" = "\$(cat \$BEHAVE 2> /dev/null)" ] && word="JOB FAILED: made up"
      case \$name in *prep) word="CPU JOB DONE prep" ;; *choose) mkdir -p \$FAKE/out/burden_feasibility_20261102/adni/stage353; echo B > \$FAKE/out/burden_feasibility_20261102/adni/stage353/CHOICE; echo "SCORE A: x" >> \$log; word="CPU JOB DONE choose" ;;
        *score) o=\$FAKE/out/burden_feasibility_20261102/adni/stage353; mkdir -p \$o/logs; echo RULES > \$o/rule.txt; echo "RECOUNT AGREES" > \$o/logs/recount.log; echo "012_S_3456" > \$o/result.json; word="TUNED PAIR DONE" ;; esac
      rm -f \$FAKE/running/\$name; echo "2026 \$word" >> \$log ) > /dev/null 2>&1 &
    [ "\$name" = "\$(cat \$FAKE/breaks 2> /dev/null)" ] && return 1
    return 0
}
export -f runai
exec bash -c "\${*//\/nfs\/home\/nglazman\/crl-2\/multiview-crl/\$FAKE}"
EOT
}
go() { S353_HERE=$HERE S353_REMOTE=$FAKE/remote.sh S353_POLL=1 bash -c "$(cat "$H/auto353.sh")" > "$W/$1.log" 2>&1; echo "status $?"; }
names() { awk '{print $2}' "$FAKE/submissions" | tr '\n' ' '; }
bad=0; want() { if [ "$2" = "$3" ]; then echo "ok: $1"; else echo "WRONG: $1: $2, wanted $3"; bad=1; fi; }
ALL="burden-s353-prep burden-s353-tune-a burden-s353-tune-b burden-s353-tune-c burden-s353-choose burden-s353-final-s42 burden-s353-final-s1 burden-s353-final-s2 burden-s353-score "
fresh whole; want "the whole path" "$(go whole)" "status 0"; want "nine jobs in order" "$(names)" "$ALL"
want "at most two others running" "$(awk '{print $3}' "$FAKE/submissions" | sort -n | tail -n 1)" 2
want "a result with a subject ID stays there" "$(ls "$HERE/out/result.json" 2> /dev/null; grep -c 'not copied' "$W/whole.log")" 1
want "started again" "$(go again)" "status 0"; want "nothing is submitted twice" "$(names)" "$ALL"
fresh others; echo " burden-s352-x  Training  Runai  Pending  nglazman Yes 0/1 0.00" > "$FAKE/others"; want "stage 352 waits" "$(go others)" "status 0"
want "at most one other running" "$(awk '{print $3}' "$FAKE/submissions" | sort -n | tail -n 1)" 1
fresh others2; echo " burden-s350-a  Training  Runai  Failed  nglazman Yes 0/- 0.00" > "$FAKE/others"; want "stage 350 waits, listed as Failed" "$(go others2)" "status 0"
want "at most one other running then" "$(awk '{print $3}' "$FAKE/submissions" | sort -n | tail -n 1)" 1
fresh fails; echo burden-s353-tune-b > "$FAKE/behave"; want "a failed run" "$(go fails)" "status 1"; want "nothing after it" "$(names | grep -cE 'choose|final')" 0
want "no second try" "$(go fails2)" "status 1"; want "still four jobs" "$(wc -l < "$FAKE/submissions")" 4
fresh weak; echo 3 > "$FAKE/logout"; echo burden-s353-tune-a > "$FAKE/breaks"; want "a login that runs out, a call that breaks off" "$(go weak)" "status 0"; want "nine jobs once" "$(names)" "$ALL"
fresh full; mkdir -p "$HERE/submitted"; touch "$HERE"/submitted/burden-s353-tune-{a,b,c,d,e,f}; S353_HERE=$HERE; (cd "$HERE"; D=x; for f in tune353.py whole353.py warm.py fair353.py recount353.py job_train353.sh job_cpu353.sh job_score353.sh; do mkdir -p "$FAKE/out/burden_feasibility_20261102/stage353"; cp $f "$FAKE/out/burden_feasibility_20261102/stage353/"; done; mkdir -p "$FAKE/out/burden_feasibility_20261102/adni/logs"; for x in a b c; do echo "JOB DONE" > "$FAKE/out/burden_feasibility_20261102/adni/logs/stage353_tune_$x.log"; done)
want "a seventh GPU run" "$(go full)" "status 1"; want "it says why" "$(grep -c 'six GPU runs are used up' "$W/full.log")" 1
echo "TEST AUTO $([ $bad = 0 ] && echo PASSES || echo FAILS)"
