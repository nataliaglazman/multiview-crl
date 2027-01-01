#!/bin/bash
# Stage 424: go424.sh whole, start to end, with a made-up cluster (a local folder; ssh, scp and runai are stand-ins; nothing leaves this machine). After stage 416's test_go416.sh.   bash test_go424.sh WORK
# The stand-in runai writes the job's own last line, a step time and the seconds used, and a choice.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); W=$1; [ ! -e "$W" ] || { echo "$W exists"; exit 1; }; mkdir -p "$W"; bad=0
REAL="RULES.md saved424.txt tune424.py read424.py job_train424.sh job_cpu424.sh job_read424.sh"
fail() { echo "NOT AS IT SHOULD BE: $*"; bad=1; }
# CASE | approval files | choice | step times E H F | what fails | words that must come | names that must be sent, in order
run() {
    local case=$1 files=$2 con=$3 auto=$4 te=$5 th=$6 tf=$7 fails=$8 word=$9 names=${10} T=$W/${1// /_}
    if [ ! -d "$T" ]; then
        mkdir -p "$T"/{bin,s,nfs}; cp "$HERE"/{go424.sh,frozen.sha256,check_copy424.txt} "$T/s/"; for f in $REAL; do cp "$HERE/$f" "$T/s/"; done
        for f in $files; do echo "made up for the test" > "$T/s/$f"; done
        sed "s#^HOST=aicheadnode REPO=[^ ]*#HOST=nowhere REPO=$T/nfs#" "$HERE/../stage368/resources.sh" > "$T/resources.sh"
        local R=$T/nfs/out/burden_feasibility_20261102 A f; A=$R/adni; mkdir -p "$A/logs" "$A/stage353/s353_tune" "$A/bank_n4_96"
        # the files the go script asks for by checksum: made up here, and the copies' checksums with them
        (cd "$T/s"; grep -ohE '(stage[0-9a-z/_]+|adni/[0-9a-z/_]+)\.[a-z]+:[0-9a-f]{12}' job_train424.sh job_cpu424.sh | grep -v '^stage424/' | sort -u | while IFS=: read -r f _; do mkdir -p "$R/$(dirname $f)"; echo "$f" > "$R/$f"; s=$(sha256sum "$R/$f" | cut -c1-12); sed -i "s#$f:[0-9a-f]*#$f:$s#" job_train424.sh job_cpu424.sh; done
            while read -r _ f _; do [[ $f == \$H* ]] && continue; g=${f/\$A/$A}; g=${g/\$D/$R}; [[ $g == /* ]] || g=$T/nfs/$g; mkdir -p "$(dirname "$g")"; [ -e "$g" ] || echo "$f" > "$g"; sed -i "s#^check $f .*#check $f $(sha256sum "$g" | cut -c1-12)#" job_read424.sh; done < <(grep '^check ' job_read424.sh)
            while read -r f _; do mkdir -p "$A/$(dirname "$f")"; echo "$f" > "$A/$f"; echo "$f $(sha256sum "$A/$f" | cut -c1-12)"; done < "$HERE/saved424.txt" > saved424.txt)
        for f in stage353/s353_tune/{train_ids,val_t1,test_flair}.npy bank_n4_96/train_{t1,flair}.npy; do echo x > "$A/$f"; done
        echo '{"parts": {"train": 941, "val": 120, "test": 60}}' > "$A/stage353/s353_tune/bank_meta.json"
        (cd "$T/s" && sha256sum go424.sh $REAL check_copy424.txt > tested.sha256)
        printf '#!/bin/bash\nwhile [[ $1 = -* ]]; do shift 2; done; shift\nif [ $# = 0 ]; then exec bash -s; else exec bash -c "$*"; fi\n' > "$T/bin/ssh"
        printf '#!/bin/bash\na=("$@"); s=${a[-2]#nowhere:} d=${a[-1]#nowhere:}; exec cp "$s" "$d"\n' > "$T/bin/scp"
        printf '#!/bin/bash\necho Avail; echo 12397G\n' > "$T/bin/df" # the cluster's free space
        cat > "$T/bin/runai" <<END
#!/bin/bash
if [ "\$3" = list ]; then echo "Workload a b Status"; cat "$T/sent" 2> /dev/null; exit 0; fi
n=\$4; cmd="\${!#}"; echo "\$n x x Running" >> "$T/sent"; echo "\$n :: \$cmd" >> "$T/commands"
o="$A/stage424"; mkdir -p "\$o/curves"; log=$T/nfs/\$(grep -o 'out/[^ ]*\.log' <<< "\$cmd")
j=\${n#burden-s424-}; last="now JOB DONE \$j"
case \$j in
    tune-e) echo $te > \$o/steptime_tune_E; echo \$(awk 'BEGIN {printf "%d", $te * 20000 + 600}') > \$o/seconds_tune_E; echo '{}' > \$o/curves/tune_E.json ;;
    tune-h) echo $th > \$o/steptime_tune_H; echo \$(awk 'BEGIN {printf "%d", $th * 20000 + 600}') > \$o/seconds_tune_H; echo '{}' > \$o/curves/tune_H.json ;;
    tune-f) if [ $tf = small ]; then last="now JOB DONE F does not fit the card"; echo 300 > \$o/seconds_tune_F; else echo $tf > \$o/steptime_tune_F; echo \$(awk 'BEGIN {printf "%d", ($tf + 0) * 20000 + 600}') > \$o/seconds_tune_F; echo '{}' > \$o/curves/tune_F.json; fi ;;
    choose) echo $con > \$o/CHOICE_contrastive; echo $auto > \$o/CHOICE_autoencoder; echo '{}' > \$o/choice.json ;;
    final-*) k=\${j#final-}; k=\${k%-s*}; echo '{}' > \$o/curves/final_\${k^^}_s\${j##*-s}.json ;;
    read) for f in result join gates; do echo '{}' > \$o/\$f.json; done; echo words > \$o/rule.txt ;;
esac
[[ " $fails " != *" \$j "* ]] || last="now JOB FAILED: made up"
echo "\$last" > "\$log"
END
        chmod +x "$T"/bin/*
    fi
    echo "== $case"
    if ! PATH=$T/bin:$PATH bash -c 'type -p ssh' | grep -q "^$T/bin/ssh"; then echo "the stand-ins are not used"; exit 1; fi
    PATH=$T/bin:$PATH INSIDE=1 S424_HERE=$T/s S424_RESOURCES=$T/resources.sh S424_WAIT=.05 bash "$T/s/go424.sh" > "$T/said" 2>&1 < /dev/null
    grep -v ' sent \| JOB DONE ' "$T/said" | sed 's/^20[0-9-]* [0-9:]* /  /' | cut -c1-330
    local sent; sent=$(awk '{sub("burden-s424-", "", $1); printf "%s%s", s, $1; s = " "}' "$T/sent" 2> /dev/null); echo "  sent: ${sent:-nothing}"
    [ "$sent" = "$names" ] || fail "$case: sent"; grep -qF -- "$word" "$T/said" || fail "$case: words '$word'"
}
E="final-e-s42 final-e-s1 final-e-s2" H="final-h-s42 final-h-s1 final-h-s2" F="final-f-s42 final-f-s1 final-f-s2" A2="tune-e tune-h" A3="tune-e tune-h tune-f"
run "no approval" "" E H 0.45 0.45 0.9 "" "REFUSED: there is no file APPROVED" ""
run "nothing new" "APPROVED" D C 0.45 0.45 0.9 "" "no new set-up is chosen: no final run" "$A2 choose read"
run "E alone fits 29 h" "APPROVED" E C 0.45 0.45 0.9 "" " END" "$A2 choose $E read"
run "E and H do not fit 29 h" "APPROVED" E H 0.60 0.60 0.9 "" "OVER THE LIMIT" "$A2 choose"
run "E and H do not fit 29 h" "APPROVED" E H 0.60 0.60 0.9 "" "OVER THE LIMIT" "$A2 choose"   # started again: the same stop
run "E and H fit 40 h" "APPROVED APPROVED_F" E H 0.45 0.45 0.9 "" " END" "$A3 choose $E $H read"
run "E and H slow, over 40 h" "APPROVED APPROVED_F" E H 0.60 0.65 1.10 "" "OVER THE LIMIT" "$A3 choose"
run "F and H over 40 h" "APPROVED APPROVED_F" F H 0.45 0.45 0.9 "" "OVER THE LIMIT" "$A3 choose"
run "F and H fit if fast" "APPROVED APPROVED_F" F H 0.35 0.35 0.7 "" " END" "$A3 choose $F $H read"
run "H alone" "APPROVED APPROVED_F" D H 0.45 0.45 0.9 "" " END" "$A3 choose $H read"
run "F does not fit the card" "APPROVED APPROVED_F" E C 0.45 0.45 small "" " END" "$A3 choose $E read"
run "a tuning run fails" "APPROVED APPROVED_F" E C 0.45 0.45 0.9 "tune-h" "tuning runs H; nothing is chosen" "$A3"
run "a tuning run fails" "APPROVED APPROVED_F" E C 0.45 0.45 0.9 "tune-h" "tuning runs H; nothing is chosen" "$A3"   # started again: the failed job is not sent again
run "a final run fails" "APPROVED" E C 0.45 0.45 0.9 "final-e-s1" "final runs E-s1; nothing is read" "$A2 choose $E"
run "the choice fails" "APPROVED" E C 0.45 0.45 0.9 "choose" "STOPS: the choice" "$A2 choose"
T=$W/E_alone_fits_29_h; echo "a finished stage started again sends nothing: $(PATH=$T/bin:$PATH INSIDE=1 S424_HERE=$T/s S424_RESOURCES=$T/resources.sh S424_WAIT=.05 bash "$T/s/go424.sh" | tail -n 1 | cut -c21-); $(wc -l < "$T/sent") names in all"; [ "$(wc -l < "$T/sent")" = 7 ] || fail "again"
echo "== limits given to the final runs"
for c in E_alone_fits_29_h E_and_H_fit_40_h H_alone; do
    T=$W/$c; cap=29; [ -e "$T/s/APPROVED_F" ] && cap=40
    u=$(cat "$T"/nfs/out/burden*/adni/stage424/seconds_tune_* | awk '{s += $1} END {print s}'); g=$(grep -oE 'job_train424.sh final [EFH] [0-9]+ [0-9]+' "$T/commands" | awk '{s += $NF; n++} END {print s, n}')
    echo "  $c: tuning $u s, limits of the final runs together $g; at most $((cap * 3600))"; [ $((u + ${g% *})) -le $((cap * 3600)) ] || fail "$c: the limits together pass the cap"
done
echo "== refusals"
T=$W/no_approval; go() { PATH=$T/bin:$PATH S424_HERE=$T/s S424_RESOURCES=$T/resources.sh S424_WAIT=.05 "$@" bash "$T/s/go424.sh" 2>&1 < /dev/null | tail -n 1 | cut -c1-200; }
expect() { echo "  $1: $3"; [[ $3 == *"$2"* ]] || fail "$1"; [ ! -e "$T/sent" ] || fail "$1: something was sent"; }
expect "dry run without approval" "DRY RUN PASSES" "$(go env DRY=1)"; [ ! -e "$T/nfs/out/burden_feasibility_20261102/stage424" ] || fail "the dry run copied files"
echo yes > "$T/s/APPROVED"
echo "# changed" >> "$T/s/read424.py"; expect "a file changed after the rehearsal" "a file changed after the rehearsal" "$(go env INSIDE=1)"; cp "$HERE/read424.py" "$T/s/"
echo " " >> "$T/s/RULES.md"; expect "changed rules" "the rules are not frozen" "$(go env INSIDE=1)"; cp "$HERE/RULES.md" "$T/s/"
f=$T/nfs/out/burden_feasibility_20261102/stage404/warm.py; cp "$f" "$T/w"; echo x >> "$f"; expect "another trainer on the cluster" "not the checked files on the cluster" "$(go env INSIDE=1)"; cp "$T/w" "$f"
mv "$T/bin/runai" "$T/bin/runai_"; printf '#!/bin/bash\necho login expired; exit 1\n' > "$T/bin/runai"; chmod +x "$T/bin/runai"; expect "no login" "Run:ai does not answer" "$(go env INSIDE=1)"
r=$(PATH=$T/bin:$PATH S424_HERE=$T/s bash "$T/s/go424.sh" dry | tail -n 1); expect "a word after the script" "no arguments" "$r"
[ $bad = 0 ] && echo "TEST GO 424 PASSES" || echo "TEST GO 424 FAILS"
