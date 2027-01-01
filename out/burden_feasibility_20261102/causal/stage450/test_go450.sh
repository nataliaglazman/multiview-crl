#!/bin/bash
# Stage 450: go450.sh against a stand-in cluster in WORK; nothing real is asked or sent.   bash test_go450.sh WORK
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); W=$1; [ ! -e "$W" ] || { echo "$W exists"; exit 1; }; bad=0
new() { # a fresh folder with this stage's files and an empty stand-in cluster
    X=$W/$1; mkdir -p "$X/here" "$X/cluster/adni/logs" "$X/bin"; cp "$S"/{RULES.md,frozen.sha256,saved450.txt,known450.json,warm.py,whole450.py,check450.py,style450.py,read450.py,job_*.sh,go450.sh} "$X/here/"; chmod u+w "$X/here/RULES.md"
    (cd "$X/here" && sha256sum ./*.py ./*.sh > tested.sha256)
    cat > "$X/res.sh" <<EOT
HOST=fake REPO=$X D=cluster R=$X/cluster CPU=cpu GPU=gpu
remote() { bash "$X/bin/remote" "\$@"; }
scp() { local a=\${@: -2:1} b=\${@: -1}; cp "\${a#fake:}" "\${b#fake:}"; }
EOT
    cat > "$X/bin/remote" <<EOT
case "\$*" in
    *"standard list"*) [ -e $X/nologin ] && { echo "please login"; exit 1; }; echo Workload; cat $X/jobs 2> /dev/null; exit 0 ;;
    *"standard submit"*) n=\$(grep -oE 'burden-s450-[a-z0-9-]+' <<< "\$*" | head -n 1); echo "\$n " >> $X/jobs; echo "\$*" >> $X/sends; l=\$(grep -oE 'stage450_[a-z0-9_]+\.log' <<< "\$*" | head -n 1)
        w="JOB DONE made up"; [ -e "$X/fails_\$n" ] && w="JOB FAILED: made up"; echo "2026 \$w" > $X/cluster/adni/logs/\$l; mkdir -p $X/cluster/adni/stage450/curves; for f in curves/H_s42.json curves/H_s1.json curves/H_s2.json style_report.json result.json join.json rule.txt; do echo made > $X/cluster/adni/stage450/\$f; done; exit 0 ;;
    *"df -BG"*) echo 500G; exit 0 ;;
esac
bash -c "\$*"
EOT
    cat > "$X/bin/ssh" <<'EOT'
#!/bin/bash
cat > /dev/null; echo checked
EOT
    chmod +x "$X/bin/ssh"
    # scp's "fake:path" is read by the function above; the script's own copies go there too
}
go() { S450_HERE=$X/here S450_RESOURCES=$X/res.sh S450_WAIT=1 S450_RETRY=1 S450_HOUR=3 INSIDE=1 PATH=$X/bin:$PATH "$@" bash "$X/here/go450.sh" 2>&1 | cut -c12-260; }
check() { [ "$2" = "$3" ] && echo "   right: $1" || { echo "   WRONG: $1: $2, not $3"; bad=1; }; }
count() { grep -c . "$X/sends" 2> /dev/null || echo 0; }
echo "== all goes well"; new well; go env; check "five jobs, each once" "$(count)" 5; check "order" "$(cut -d' ' -f1 "$X/jobs" | sed 's/burden-s450-//' | tr '\n' ' ')" "h-42 h-1 h-2 style read "; check "results are back" "$(ls "$X/here/back" | wc -l)" 12; go env | tail -n 1; check "a second start sends nothing" "$(count)" 5
echo "== dry"; new dry; go env DRY=1 | tail -n 8; check "nothing sent" "$(count)" 0; check "nothing copied" "$(ls "$X/cluster/stage450" 2> /dev/null | wc -l)" 0
echo "== a training fails"; new fails; touch "$X/fails_burden-s450-h-1"; go env | tail -n 2; check "only the three trainings" "$(count)" 3
echo "== changed scans fail"; new sfails; touch "$X/fails_burden-s450-style"; go env | tail -n 2; check "four" "$(count)" 4
echo "== no login"; new login; touch "$X/nologin"; go env | tail -n 2; check "nothing sent" "$(count)" 0
echo "== a changed file; changed rules"; new changed; echo "# x" >> "$X/here/read450.py"; go env | tail -n 1; check "nothing sent" "$(count)" 0; new rules; echo x >> "$X/here/RULES.md"; go env | tail -n 1; check "nothing sent" "$(count)" 0
[ $bad = 0 ] && echo "TEST GO 450 PASSES" || echo "TEST GO 450 FAILS"
