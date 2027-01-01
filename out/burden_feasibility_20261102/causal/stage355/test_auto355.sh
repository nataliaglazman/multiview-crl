#!/bin/bash
# Stage 355: the pilot's watcher against a made-up cluster (a folder and a pretend runai; nothing leaves this PC). After stage 353's test_auto353.sh.   bash test_auto355.sh WORK
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd) W=${1:?}; [ ! -e "$W" ] || { echo "$W exists"; exit 1; }; mkdir -p "$W"
B=out/burden_feasibility_20261102
fresh() {  # NAME LOW_OF_CON_32 PASSING
    HERE=$W/$1/here FAKE=$W/$1/cluster; mkdir -p "$HERE" "$FAKE/state" "$FAKE/running" "$FAKE/$B/adni/logs" "$FAKE/$B/adni/stage353" "$FAKE/$B/adni/stage355"/{lows,parts,logs,curves}
    cp "$H"/{pilot355,next355,spots355,recount_pilot355}.py "$H"/job_{train,cpu}355.sh "$HERE/"; echo "MOCK 355 PASSES" > "$HERE/mock355.log"; touch -d '+1 second' "$HERE/mock355.log"
    echo C > "$FAKE/$B/adni/stage353/CHOICE"; echo "{\"pass\": $3}" > "$FAKE/$B/adni/stage355/read.json"; echo "$2" > "$FAKE/low"
    cat > "$FAKE/remote.sh" <<EOT
#!/bin/bash
export FAKE=$FAKE
runai() {
    A=\$FAKE/$B/adni
    if [ "\$3" = list ]; then
        if [ -e \$FAKE/logout ]; then n=\$(cat \$FAKE/logout); [ \$n -gt 0 ] && { echo \$((n - 1)) > \$FAKE/logout; echo "token has expired, runai login"; return 0; }; fi
        echo " Workload  Type  Status"; cat \$FAKE/others 2> /dev/null; for j in \$(ls \$FAKE/state); do echo " \$j  Training  Runai  Running  nglazman Yes 1/1 1.00"; done; return 0
    fi
    name=\$4; all="\$*"; log=\$A/logs/\$(basename "\$(grep -o '[^ ]*\.log' <<< "\$all" | tail -n 1)"); tag=\$(basename \$log .log); tag=\${tag#stage355_}
    echo "\$name \$(ls \$FAKE/running | wc -l) \$(grep -c 'gpu-devices-request 1' <<< "\$all")" >> \$FAKE/submissions; touch \$FAKE/state/\$name
    case \$tag in con_* | ae_*) touch \$FAKE/running/\$name ;; esac
    ( echo START > \$log; sleep 3; word="JOB DONE \$tag"
      case \$tag in banks) word="CPU JOB DONE banks" ;; score) echo RULES > \$A/stage355/pilot.txt; echo "012_S_3456" > \$A/stage355/pilot.json; echo "RECOUNT AGREES" > \$A/stage355/logs/recount_pilot.log; word="CPU JOB DONE score" ;;
        *) l=0.9; [ \$tag = con_32 ] && l=\$(cat \$FAKE/low); touch \$A/stage355/parts/\$tag.npz; [ "\$tag" = "\$(cat \$FAKE/behave 2> /dev/null)" ] || echo "{\"low\": \$l}" > \$A/stage355/lows/\$tag.json ;; esac
      [ "\$tag" = "\$(cat \$FAKE/behave 2> /dev/null)" ] && word="JOB FAILED: made up"
      rm -f \$FAKE/running/\$name; echo "2026 \$word" >> \$log ) > /dev/null 2>&1 &
    [ "\$tag" = "\$(cat \$FAKE/breaks 2> /dev/null)" ] && return 1
    return 0
}
export -f runai
exec bash -c "\${*//\/nfs\/home\/nglazman\/crl-2\/multiview-crl/\$FAKE}"
EOT
}
go() { GO=${GO-yes} S355_HERE=$HERE S355_REMOTE=$FAKE/remote.sh S355_POLL=1 timeout "${2:-300}" bash -c "$(cat "$H/auto355.sh")" > "$W/$1.log" 2>&1; echo "status $?"; }
names() { awk '{sub("burden-s355-", ""); print $1}' "$FAKE/submissions" 2> /dev/null | tr '\n' ' '; }
bad=0; want() { if [ "$2" = "$3" ]; then echo "ok: $1"; else echo "WRONG: $1: $2, wanted $3"; bad=1; fi; }
ALL="banks con-32 ae-32 con-16 ae-16 con-8 ae-8 con-4 ae-4 score "
fresh nogo 0.9 "[32]"; want "without a go" "$(GO= go nogo)" "status 1"; want "nothing submitted" "$(names)" ""
fresh whole 0.9 "[4, 8, 16, 32]"; want "the whole path" "$(go whole)" "status 0"; want "eight runs, largest first" "$(names)" "$ALL"
want "at most one other GPU run going at a submission" "$(awk '{print $2}' "$FAKE/submissions" | sort -n | tail -n 1)" 1
want "eight jobs ask for one GPU" "$(awk '{s += $3} END {print s}' "$FAKE/submissions")" 8
want "a result with a subject ID stays there" "$(ls "$HERE/out/pilot.json" 2> /dev/null; grep -c 'not copied' "$W/whole.log")" 1
want "started again" "$(go again)" "status 0"; want "nothing is submitted twice" "$(names)" "$ALL"
fresh weak 0.2 "[16, 32]"; want "contrastive under .30 at 32" "$(go weak)" "status 0"; want "one pair at 4 times the contrast, then the end" "$(names)" "banks con-32 ae-32 con-32x4 ae-32x4 score "
for row in "burden-s350-a Pending 0/1" "burden-s352-a Failed 0/-" "burden-s353-final-s1 Pending 0/1"; do set -- $row
    fresh "wait_$1" 0.9 "[32]"; echo " $1  Training  Runai  $2  nglazman Yes $3 0.00" > "$FAKE/others"; want "$1 waits ($2 $3)" "$(go "wait_$1" 15)" "status 124"; want "no GPU run" "$(names)" "banks "
done
fresh over 0.9 "[32]"; echo " burden-s353-tune-a  Training  Runai  Failed  nglazman Yes 0/- 0.00" > "$FAKE/others"; echo "2026 JOB DONE x" > "$FAKE/$B/adni/logs/stage353_tune_a.log"
want "a finished job listed as Failed does not hold it up" "$(go over)" "status 0"; want "both runs" "$(names)" "banks con-32 ae-32 score "
fresh fails 0.9 "[16, 32]"; echo ae_32 > "$FAKE/behave"; want "a failed run" "$(go fails)" "status 1"; want "no scoring" "$(names | grep -c score)" 0
n=$(names); want "no second try" "$(go fails2)" "status 1"; want "the same jobs" "$(names)" "$n"
fresh login 0.9 "[32]"; echo 3 > "$FAKE/logout"; echo con_32 > "$FAKE/breaks"; want "a lost login, a call that breaks off" "$(go login)" "status 0"; want "each job once" "$(names)" "banks con-32 ae-32 score "
fresh full 0.9 "[16, 32]"; (cd "$HERE"; mkdir -p submitted "$FAKE/$B/stage355"; cp *.py job_*.sh "$FAKE/$B/stage355/"; for x in banks con_a con_b con_c con_d ae_a ae_b ae_c ae_d; do date > submitted/$x; echo "2026 CPU JOB DONE $x" > "$FAKE/$B/adni/logs/stage355_$x.log"; done)
want "a ninth GPU run" "$(go full)" "status 1"; want "it says why" "$(grep -c 'eight GPU runs are used up' "$W/full.log")" 1
echo "TEST AUTO 355 $([ $bad = 0 ] && echo PASSES || echo FAILS)"
