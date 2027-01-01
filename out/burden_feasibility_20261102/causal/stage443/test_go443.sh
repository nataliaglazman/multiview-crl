#!/bin/bash
# go443.sh whole, start to end, with a made-up cluster (a local folder; ssh, scp and runai are stand-ins; nothing leaves this machine). After stage 438's test_go438.sh.   bash test_go443.sh WORK
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); W=$1; [ ! -e "$W" ] || { echo "$W exists"; exit 1; }; mkdir -p "$W"; bad=0
fail() { echo "NOT AS IT SHOULD BE: $*"; bad=1; }
make() { # CASE
    T=$W/$1; R=$T/nfs/out/burden_feasibility_20261102; A=$R/adni; mkdir -p "$T"/{bin,s} "$A"/{logs,runs}
    cp "$HERE"/{go443.sh,NOTES.md,check443.py,export443.py,read443.py,recount443.py,job_first443.sh,job_train443.sh,job_score443.sh} "$T/s/"
    sed "s#^HOST=aicheadnode REPO=[^ ]*#HOST=nowhere REPO=$T/nfs#" "$HERE/../stage368/resources.sh" > "$T/resources.sh"
    (cd "$T/s"
        put() { mkdir -p "$(dirname "$1")"; [ -e "$1" ] || echo "$2" > "$1"; sha256sum "$1" | cut -c1-12; }
        for j in job_first443.sh job_train443.sh; do for x in $(grep -ohE '(stage|adni/)[A-Za-z0-9_/.]+:[0-9a-f]{12}' $j | sort -u); do f=${x%:*}; [[ $f == stage443/* ]] || sed -i "s#$x#$f:$(put "$R/$f" "$f")#" $j; done; done
        while read -r c f h; do case $f in '$H'*) echo "$c $f $h" ;; *) g=${f/\$A/$A}; g=${g/\$D/$R}; [[ $g == /* ]] || g=$T/nfs/$g; echo "check $f $(put "$g" "$f")" ;; esac; done < <(grep '^check ' job_score443.sh) > ../checks
        { grep -v '^check ' job_score443.sh; cat ../checks; } > ../job; cp ../job job_score443.sh
        echo "12 networks: Natalia, made up" > approved.txt; sha256sum *.py job*.sh NOTES.md > frozen.sha256)
    for x in t_a_42 t_b_42 t_a_1 t_b_1 ae_a_42 ae_b_42 ae_a_1 ae_b_1; do echo x > "$A/logs/stage438_$x.log"; done
    for k in 64 1024 avg cell; do for s in 42 1 2; do echo x > "$A/logs/stage430_${k}_s$s.log"; done; done
    cat > "$T/bin/tick" <<END
#!/bin/bash
T=$T A=$A
# one running network ends at every fourth question
n=\$((\$(cat "\$T/n" 2> /dev/null || echo 0) + 1)); echo \$n > "\$T/n"
if [ \$((n % 12)) = 0 ]; then for l in \$(ls -tr "\$A"/logs/stage443_*_c*.log 2> /dev/null); do tail -n 1 \$l | grep -q JOB && continue; m=\$(basename \$l .log); m=\${m#stage443_}
    if grep -qx "\$m" "\$T/fails" 2> /dev/null; then echo "now JOB FAILED: made up" >> \$l; else echo "now JOB DONE \$m" >> \$l; fi; break; done; fi
END
    printf '#!/bin/bash\nwhile [[ $1 = -* ]]; do shift 2; done; shift\ntick\nexec bash -c "$*"\n' > "$T/bin/ssh"
    printf '#!/bin/bash\na=("$@"); cp "${a[-2]#nowhere:}" "${a[-1]#nowhere:}"\n' > "$T/bin/scp"
    cat > "$T/bin/runai" <<END
#!/bin/bash
# plan files: pending (names that wait), fails (names), slow (every network ends only after so many more questions)
T=$T A=$A
if [ "\$3" = list ]; then
    echo "Workload a b Status"; cat "\$T/there" 2> /dev/null; [ -e "\$T/pending" ] && { cat "\$T/pending"; echo asked >> "\$T/seen"; [ \$(wc -l < "\$T/seen") -ge 5 ] && rm "\$T/pending"; }
    exit 0
fi
name=\$4; cmd="\${!#}"; echo "\$name" >> "\$T/asked"; echo "\$name x x Running" >> "\$T/there"; echo "\$name :: \$cmd" >> "\$T/commands"
o=\$A/stage443; mkdir -p \$o/{curves,logs}; log=\$T/nfs/\$(grep -o 'out/[^ ]*\.log' <<< "\$cmd")
going=\$(for l in "\$A"/logs/stage443_*_c*.log; do [ -e \$l ] && { tail -n 1 \$l | grep -q JOB || echo x; }; done | wc -l); echo \$((going + 1)) >> "\$T/together"
case \$name in
    *first) echo 900 > \$o/seconds_first; grep -qx first "\$T/fails" 2> /dev/null && echo "now JOB FAILED: made up" > \$log || echo "now JOB DONE first" > \$log ;;
    *net*) m=\${name#burden-s443-net-}; m=\${m//-/_}; echo running > \$log; cat "\$T/seconds" 2> /dev/null > \$o/seconds_\$m || echo 23000 > \$o/seconds_\$m; echo '{}' > \$o/curves/\$m.json ;;
    *compare) for f in result.json bias.json plot.json gate.json draws.npz bias_draws.npz rule.txt bias.txt measures.csv logs/{arms,result,bias,biasresult}.log; do echo "RESULT x" > \$o/\$f; done; echo "now JOB DONE comparison" > \$log ;;
esac
END
    chmod +x "$T"/bin/*
    echo 'print("COUNTED AGAIN: agrees")' > "$T/s/recount443.py"; (cd "$T/s"; sha256sum *.py job*.sh NOTES.md > frozen.sha256)
}
go() { PATH=$T/bin:$PATH S443_HERE=$T/s S443_RESOURCES=$T/resources.sh S443_WAIT=.02 timeout 300 "$@" bash "$T/s/go443.sh" > "$T/said" 2>&1 < /dev/null; }
look() { # WORDS COUNT-OF-JOBS
    echo "  $(tail -n 1 "$T/said" | cut -c1-220)"; grep -qF -- "$1" "$T/said" || fail "$(basename "$T"): words '$1'"; n=$(cat "$T/asked" 2> /dev/null | wc -l); [ "$n" = "$2" ] || fail "$(basename "$T"): $n jobs, not $2"
    [ "$(sort "$T/asked" 2> /dev/null | uniq -d | wc -l)" = 0 ] || fail "a job twice"; [ "$(sort -n "$T/together" 2> /dev/null | tail -n 1)" -le 4 ] 2> /dev/null || [ "$2" = 0 ] || fail "more than four at once"; }
echo "== all goes well"; make well; go; look "WATCHER DONE" 14; sort -n "$T/together" | uniq -c | tr '\n' ';'; echo; cut -d' ' -f1 "$T/commands" | tr '\n' ' '; echo; tail -n 2 "$T/commands" | grep -o 'bash out.*>>'; ls "$T/s/back" | wc -l; go; look "WATCHER DONE" 14
echo "== others wait for a card"; make pending; echo "burden-s777-x Pending" > "$T/pending"; go; grep "waiting for a card" "$T/said" | head -n 1; look "WATCHER DONE" 14
echo "== stage 438 is not all sent"; make before; rm "$A/logs/stage438_t_b_1.log"; go timeout 6; look "stages 438 and 430 are not all sent" 1; echo x > "$A/logs/stage438_t_b_1.log"; go; look "WATCHER DONE" 14
echo "== the rehearsal fails"; make first; echo first > "$T/fails"; go; look "WATCHER STOPS: the first job" 1
echo "== a network fails"; make net; echo small_c256_s42 > "$T/fails"; go; look "WATCHER STOPS: a network failed" "$(wc -l < "$T/asked")"; [ "$(wc -l < "$T/asked")" -lt 14 ] || fail "went on"; grep -q compare "$T/asked" && fail "read all the same"
echo "== the last network fails"; make last; echo small_c64_s2 > "$T/fails"; go; look "nothing is read" 13
echo "== the hours are used up"; make hours; echo 45000 > "$T/seconds"; go; look "another network could pass 90" "$(wc -l < "$T/asked")"; [ "$(wc -l < "$T/asked")" -lt 9 ] || fail "too many hours"
echo "== refusals"; make refuse
go env DRY=1; look "DRY RUN PASSES" 0; grep -c "would submit" "$T/said"; [ ! -e "$R/stage443" ] || fail "dry run wrote"
mv "$T/s/approved.txt" "$T/"; go; look "no approval" 0; mv "$T/approved.txt" "$T/s/"
echo x >> "$T/s/read443.py"; go; look "a frozen file changed" 0; (cd "$T/s"; sha256sum *.py job*.sh NOTES.md > frozen.sha256)
f=$R/stage421/warm.py; cp $f "$T/w"; echo x >> $f; go; look "not the checked files on the cluster" 0; cp "$T/w" $f
mkdir "$A/runs/adni_n4_192_codebatch_predict0_c1024_20k_x"; go; look "a folder is there" 0
[ $bad = 0 ] && echo "TEST GO 443 PASSES" || echo "TEST GO 443 FAILS"
