#!/bin/bash
# Stage 426: go426.sh from start to end with a made-up cluster (a local folder; ssh, scp and runai are stand-ins; nothing leaves this machine). From stage 416's test_go416.sh.   bash test_go426.sh WORK
HERE=$(cd "$(dirname "$0")" && pwd); W=$1; rm -rf "${W:?}/go"
for case in "unapproved" "t" "s t" "none" "dropped" "undecided"; do
    T=$W/go/${case// /_}; mkdir -p "$T"/{bin,stage426,stage368,nfs}; cp "$HERE"/{frozen.sha256,files.sha256,amendment.sha256} "$T/stage426/"; (cd "$HERE" && cp --parents $(awk '{print $2}' files.sha256) "$T/stage426/")
    for f in "trainer G1 PASSES" "mock MOCK 426 END" "trial TRIAL 426 END"; do echo "${f#* }" > "$T/stage426/${f%% *}.log"; done
    # the checks of the cluster's files are tried on the real cluster by DRY=1; here only the sending
    sed "s#^S=.*#S=$T/stage426#; s/sleep 60/sleep .1/; s/sleep 45/sleep 25/" "$HERE/go426.sh" | sed '/^    for pair in/,/^    free=/c\    free=999' > "$T/stage426/go426.sh"
    sed "s#^HOST=aicheadnode REPO=[^ ]*#HOST=nowhere REPO=$T/nfs#" "$HERE/../stage368/resources.sh" > "$T/stage368/resources.sh"
    (cd "$T/stage426" && sha256sum go426.sh > tested.sha256; [ "$case" = unapproved ] || echo made up > APPROVED; case "$case" in dropped) echo made up > DROPPED_T ;; undecided) ;; *) (sleep 8; echo made up > APPROVED_13H) > /dev/null 2>&1 & ;; esac)
    A=$T/nfs/out/burden_feasibility_20261102/adni; mkdir -p "$A"/{logs,made}
    printf '#!/bin/bash\nwhile [[ $1 = -* ]]; do shift 2; done; shift\nif [ $# = 0 ]; then exec bash -s; else exec bash -c "$*"; fi\n' > "$T/bin/ssh"
    printf '#!/bin/bash\na=("$@"); cp "${a[-2]#*:}" "${a[-1]#nowhere:}"\n' > "$T/bin/scp"
    cat > "$T/bin/runai" <<END
#!/bin/bash
if [ "\$3" = list ]; then echo "Workload a b Status"; cat "$T/sent" 2> /dev/null; exit 0; fi
echo "\$4 x x Running" >> "$T/sent"; echo "\$*" >> "$T/commands"; j=\${4#burden-s426-}
for f in result gates curves memorise; do echo '{}' > "$A/stage426/\$f.json"; done; echo "PILOT words" > "$A/stage426/rule.txt"
case " $case " in *" \$j "*) echo "now JOB FAILED: made up" ;; *) echo "now JOB DONE \$j" ;; esac > "$A/logs/stage426_\$j.log"
END
    chmod +x "$T"/bin/*
    echo "== case: $case"; (export PATH=$T/bin:$PATH; type ssh | grep -q "$T" && bash "$T/stage426/go426.sh"; [ "$case" = undecided ] && pkill -f "$T/[s]tage426" ; [ "$case" = none ] && { echo "-- again"; bash "$T/stage426/go426.sh" | tail -n 3; }) | sed 's/^20[0-9-]* [0-9:]* //' | cut -c1-200
    echo "sent: $(awk '{print $1}' "$T/sent" 2> /dev/null | tr '\n' ' ')"; echo "copied: $(find "$T/nfs/out/burden_feasibility_20261102/stage426" -type f 2> /dev/null | wc -l) files; brought back: $(ls "$T/stage426/back" 2> /dev/null | tr '\n' ' ')"
done
grep -o "bash -c.*" "$T/commands"; echo "TEST GO END"
