#!/bin/bash
# Stage 416: go416.sh's own steps after the first job is sent, with a made-up cluster (a local folder; ssh, scp and runai are stand-ins; nothing leaves this machine).   bash test_go416.sh WORK
HERE=$(cd "$(dirname "$0")" && pwd); W=$1; rm -rf "${W:?}/go"
for case in "x_g05" "l x_g05" "none"; do
    T=$W/go/${case// /_}; mkdir -p "$T"/{bin,stage416,stage368,nfs}; cp "$HERE"/{go416.sh,frozen.sha256,RULES.md,trainer.log} "$T/stage416/"; cp -r "$HERE/trainer" "$T/stage416/"
    sed "s#^S=.*#S=$T/stage416#; s/sleep 60/sleep .1/; s/sleep 45/sleep 25/" "$HERE/go416.sh" > "$T/stage416/go416.sh"
    sed "s#^HOST=aicheadnode REPO=[^ ]*#HOST=nowhere REPO=$T/nfs#" "$HERE/../stage368/resources.sh" > "$T/stage368/resources.sh"
    (cd "$T/stage416" && sha256sum go416.sh > tested.sha256; echo burden-s416-l > submitted.txt)
    A=$T/nfs/out/burden_feasibility_20261102/adni; mkdir -p "$A"/{logs,stage416}; for f in result gates curves memorise; do echo '{}' > "$A/stage416/$f.json"; done; echo "PILOT words" > "$A/stage416/rule.txt"
    say() { [[ " $case " = *" $1 "* ]] && echo "now JOB FAILED: made up" || echo "now JOB DONE $1"; }
    say l > "$A/logs/stage416_l.log"
    printf '#!/bin/bash\nwhile [[ $1 = -* ]]; do shift 2; done; shift\nif [ $# = 0 ]; then exec bash -s; else exec bash -c "$*"; fi\n' > "$T/bin/ssh"
    printf '#!/bin/bash\na=("$@"); f=${a[-2]}; cp "${f#*:}" "${a[-1]#nowhere:}"\n' > "$T/bin/scp"
    cat > "$T/bin/runai" <<END
#!/bin/bash
if [ "\$3" = list ]; then echo "Workload a b Status"; cat "$T/sent" 2> /dev/null; exit 0; fi
echo "\$4 x x Running" >> "$T/sent"; j=\${4#burden-s416-}; j=\${j/-/_}
case " $case " in *" \$j "*) echo "now JOB FAILED: made up" ;; *) echo "now JOB DONE \$j" ;; esac > "$A/logs/stage416_\$j.log"
END
    chmod +x "$T"/bin/*
    echo "== failing: $case"; (export PATH=$T/bin:$PATH; type ssh | grep -q "$T" && bash "$T/stage416/go416.sh") | sed 's/^20[0-9-]* [0-9:]* //'
    echo "sent: $(awk '{print $1}' "$T/sent" | tr '\n' ' ')"; echo "brought back: $(ls "$T/stage416/back" | tr '\n' ' ')"
done
